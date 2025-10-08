import docker
from google.adk.agents import Agent, LoopAgent, LlmAgent, SequentialAgent, BaseAgent
from google.adk.events import Event, EventActions
from google.adk.tools.tool_context import ToolContext
import os
from typing import List

# Initialize Docker client
client = docker.from_env()

# Set up a sandbox container based on Ubuntu
container_name = "sandbox_ubuntu"
try:
    container = client.containers.get(container_name)
    if container.status != "running":
        container.start()
except docker.errors.NotFound:
    # Create and start the container if it doesn't exist
    container = client.containers.run(
        "ubuntu:latest",
        name=container_name,
        command="tail -f /dev/null",  # Keep it running
        detach=True,
        volumes={os.path.join(os.getcwd(), "data"): {"bind": "/data", "mode": "rw"}},
    )


def run_cmd(command: List[str]) -> dict:
    """
    Executes a command-line command inside the Docker sandbox container and returns the output, error, and return code.
    """
    try:
        exec_result = container.exec_run(command)
        output = (
            exec_result.output.decode("utf-8").strip() if exec_result.output else ""
        )
        print(f"Executed command: {' '.join(command)}\nOutput: {output}")
        return {
            "stdout": output,
            "stderr": "",  # Simplified
            "returncode": exec_result.exit_code,
        }
    except Exception as e:
        print(f"Error executing command: {str(e)}")
        return {"stdout": "", "stderr": str(e), "returncode": -1}


# Ensure the data directory exists on host
os.makedirs("data", exist_ok=True)

# State keys
STATE_USER_REQUEST = "user_request"
STATE_PLANNED_COMMANDS = "planned_commands"
STATE_EXECUTION_RESULTS = "execution_results"
STATE_CURRENT_FS = "current_fs"
STATE_FEEDBACK = "feedback"


# Tool to exit the loop
def exit_loop(tool_context: ToolContext):
    """Call this ONLY when the file system matches the user's request exactly."""
    print(f"[Tool Call] exit_loop triggered by {tool_context.agent_name}")
    tool_context.actions.escalate = True
    return {}


# Custom agent to set user_request from input
class SetUserRequestAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="SetUserRequestAgent",
            description="Sets the user_request state variable from the input message.",
        )

    async def _run_async_impl(self, invocation_context):
        if invocation_context.user_content and invocation_context.user_content.parts:
            # Extract text from parts
            text = "".join(
                part.text
                for part in invocation_context.user_content.parts
                if hasattr(part, "text")
            )
            state_delta = {STATE_USER_REQUEST: text}
            actions = EventActions(state_delta=state_delta)
            yield Event(author=self.name, content=None, actions=actions)


# Custom agent to initialize loop state
class InitLoopStateAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="InitLoopStateAgent",
            description="Initializes loop state variables like feedback.",
        )

    async def _run_async_impl(self, invocation_context):
        state = invocation_context.session.state
        state_delta = {}
        if STATE_FEEDBACK not in state:
            state_delta[STATE_FEEDBACK] = ""
        if STATE_EXECUTION_RESULTS not in state:
            state_delta[STATE_EXECUTION_RESULTS] = ""
        if state_delta:
            actions = EventActions(state_delta=state_delta)
            yield Event(author=self.name, content=None, actions=actions)


# Initial Planner Agent: Plans initial commands based on user request
initial_planner_agent = LlmAgent(
    name="InitialPlannerAgent",
    model="gemini-2.0-flash",
    instruction="""You are a File System Planner. Given the user's request for creating files and folders in /data,
    plan a list of Linux commands to achieve it. Output only the list of commands as a comma-separated string.
    For writing multi-line text to files, use printf with \\n for newlines, e.g., printf 'line1\\nline2\\n' > /data/file.txt
    Example request: 'create folder data with file test.txt containing a poem'
    Planned: 'mkdir /data/data, printf "Roses are red\\nViolets are blue\\nSugar is sweet\\nAnd so are you.\\n" > /data/data/test.txt'
    User request: {{user_request}}""",
    description="Plans initial commands for file/folder creation.",
    output_key=STATE_PLANNED_COMMANDS,
)

# Loop Agents:

# Planner Agent (in loop): Plans or refines commands based on feedback
planner_agent_in_loop = LlmAgent(
    name="PlannerAgent",
    model="gemini-2.0-flash",
    instruction="""You are a File System Planner. Based on the user request and previous feedback,
    plan or refine the list of Linux commands to create the requested structure in /data.
    If no feedback, use initial plan. Output only the comma-separated list of commands.
    For writing multi-line text to files, use printf with \\n for newlines, e.g., printf 'line1\\nline2\\n' > /data/file.txt
    User request: {{user_request}}
    Feedback: {{feedback}}
    Previous commands: {{planned_commands}}""",
    description="Plans or refines commands based on feedback.",
    output_key=STATE_PLANNED_COMMANDS,
)

# Executor Agent: Executes the planned commands
executor_agent_in_loop = LlmAgent(
    name="ExecutorAgent",
    model="gemini-2.0-flash",
    instruction="""You are a Command Executor. Take the planned commands (comma-separated), split them by comma to get individual command strings.
    For each command string, call run_cmd with ['/bin/sh', '-c', cmd_str.strip()].
    Collect results.
    After all, call run_cmd with ['ls', '-l', '/data'] to get current FS state.
    Output the execution results as string.""",
    description="Executes commands in sandbox and updates FS state.",
    tools=[run_cmd],
    output_key=STATE_EXECUTION_RESULTS,
)

# Verifier Agent: Verifies if the current FS matches the request
verifier_agent_in_loop = LlmAgent(
    name="VerifierAgent",
    model="gemini-2.0-flash",
    instruction="""You are a File System Verifier. Check if the current execution results and FS state match the user request.
    If yes, call exit_loop. Else, provide feedback on what's missing or wrong.
    User request: {{user_request}}
    Execution results: {{execution_results}}
    If matched, ONLY call exit_loop. Else, output feedback.""",
    description="Verifies the file system state and decides to exit or provide feedback.",
    tools=[exit_loop],
    output_key=STATE_FEEDBACK,  # If not exiting, sets feedback
)

# Refinement Loop
refinement_loop = LoopAgent(
    name="FileSystemCreationLoop",
    sub_agents=[
        planner_agent_in_loop,
        executor_agent_in_loop,
        verifier_agent_in_loop,
    ],
    max_iterations=5,
    description="Iteratively plans, executes, and verifies file/folder creation until satisfied.",
)

# Root Sequential Agent
root_agent = SequentialAgent(
    name="SandboxFileSystemAgent",
    sub_agents=[
        SetUserRequestAgent(),
        initial_planner_agent,
        InitLoopStateAgent(),
        refinement_loop,
    ],
    description="Manages file and folder creation in a sandboxed environment using a loop of agents.",
)
