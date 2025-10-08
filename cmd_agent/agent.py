from google.adk.agents import Agent
import subprocess
from typing import List
import os

# The google_search and os imports were unused and have been removed for clarity.


def run_cmd(command: List[str]) -> dict:
    """
    Executes a command-line command and returns the output, error, and return code.

    Args:
        command (List[str]): The command to execute as a list of arguments.
                             For example: ["ls", "-l"]

    Returns:
        dict: {
            "stdout": str,   # standard output
            "stderr": str,   # standard error
            "returncode": int  # exit code (0 means success)
        }
    """
    try:
        # On Windows, prefix with 'cmd /c' to handle built-in commands like mkdir, dir, etc.
        if os.name == "nt":
            command = ["cmd", "/c"] + command
        # Pass the command as a list and use shell=False (the default) for better security.
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,  # It's good practice not to raise an exception on non-zero exit codes
        )
        return {
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "returncode": result.returncode,
        }
    except Exception as e:
        return {"stdout": "", "stderr": str(e), "returncode": -1}


list_files_command = "dir" if os.name == "nt" else "ls -l"

root_agent = Agent(
    name="cmd_agent",
    # The model name should be a valid Gemini model, e.g., "gemini-1.5-flash-001"
    model="gemini-2.0-flash",
    description=(
        "An intelligent search and command-execution assistant that helps users "
        "find accurate, verified information or perform system-level tasks when required. "
        "It determines when to use the command-line execution function to fulfill the user's request."
    ),
    instruction=(
        "You are running on the '{}' operating system. ".format(os.name)
        + "Always assist the user in a clear, polite, and concise manner. "
        "If the user asks to execute a command, generate the appropriate command for the OS "
        "and call the 'run_cmd' tool with it. "
        "For example, to list files, you should call the tool with command=['{}']. ".format(
            list_files_command
        )
        + "For informational queries, use the search tool. "
        "Always confirm the user's intent when a command might affect the system. "
    ),
    tools=[run_cmd],
)
