import os
import subprocess
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

class NumberList(BaseModel):
    numbers: list[int] = Field(..., description="A list of integers")

# 从当前目录的 .env 读取环境变量，返回 dict，不更改 os.environ
def load_dotenv(dotenv_path=".env"):
    env_vars = {}
    if not os.path.exists(dotenv_path):
        return env_vars
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in env_vars:
                env_vars[key] = value
    return env_vars

# 定义带安全检查的本地执行器
def run_bash(command: str) -> str:
    """Run a bash command and return its output."""

    # 安全检查，禁止执行可能破坏系统的命令
    dangerous = ["rm", "sudo", "shutdown", "reboot", "init", "poweroff", "> /dev/"]
    if any(cmd in command.split() for cmd in dangerous) or "> /dev/" in command:
        return f"Error: 拦截到高危命令执行请求: {command}"
    
    try:
        result = subprocess.run(command, shell=True, cwd=os.getcwd(), 
                                capture_output=True, text=True, 
                                timeout=120)
        stdout_content = result.stdout.strip()
        stderr_content = result.stderr.strip()

        # 构造详细反馈
        output = []
        if stdout_content: output.append(stdout_content)
        if stderr_content: output.append(f"STDERR: {stderr_content}")

        final_output = "\n".join(output)
        return final_output[:50000] if final_output else "(Success: Command executed with no output)"

    except subprocess.TimeoutExpired:
        return "Error: Command timed out after 120 seconds."
    except Exception as e:
        return f"Error: Unexpected system exception: {str(e)}"

# 定义系统指令和工具
ENV_VARS = load_dotenv()
SYSTEM = f"You are a helpful coding agent at {os.getcwd()}. "
"Use bash to solve tasks. Act, don't explain your thoughts unless necessary. "
"IMPORTANT: After completing the task or tool calls, always provide a concise summary of what you achieved."
TOOLS = [run_bash]
client = genai.Client(api_key=(ENV_VARS.get("GENAI_API_KEY") if ENV_VARS.get("GENAI_API_KEY") else os.getenv("GENAI_API_KEY")))
MODEL = ENV_VARS.get("MODEL") if ENV_VARS.get("MODEL") else os.getenv("MODEL")
# TOOLS = [
#         {
#             "name": "bash",
#             "description": "Run bash commands",
#             "input_schema": {
#                 "type": "object",
#                 "properties": {
#                     "command": {"type": "string", "description": "The bash command to run"},
#                 },
#                 "required": ["command"]
#             }
#         },
#     ]

# 定义一个简单的对话循环，允许模型连续生成内容并使用工具
def agent_loop(user_query: str):
    # 历史对话记录管理
    messages = [types.Content(role="user", parts=[types.Part.from_text(text=user_query)])]

    # Create a generation request
    model = MODEL
    configs = types.GenerateContentConfig(
        tools = TOOLS,
        temperature=0.1,
        # thinking_config=types.ThinkingConfig(thinking_level="low"),
        system_instruction=SYSTEM,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
        # response_mime_type="application/json",
        # response_json_schema=NumberList.model_json_schema(),
    )

    while True:
        response = client.models.generate_content(
            model=model,
            contents=messages,
            config=configs,
        )

        # 将模型的回复添加到对话历史中
        messages.append(response.candidates[0].content)

        # 判断是否结束循环，在 Gemini SDK 中也可以通过检查是否存在 function_call 来判断
        tool_calls = [part.function_call for part in response.candidates[0].content.parts if part.function_call]
        if not tool_calls:
            if response.text:
                print(f"\033[32m[Gemini]:\033[0m {response.text}")
            break

        tool_responses = []
        for call in tool_calls:
            cmd = call.args["command"]
            result = run_bash(cmd)
            # 截断过长的输出，防止撑爆上下文 (类似你代码里的 out[:50000])
            print(f"\033[90m[输出预览]: {result[:100]}...\033[0m")

            # 构造符合 Gemini 协议的函数响应
            tool_responses.append(
                types.Part.from_function_response(
                    name=call.name,
                    response={"result": result}
                )
            )

        # 将执行结果作为 user 角色回传给模型，开启下一轮“思考”
        messages.append(types.Content(role="user", parts=tool_responses))

if __name__ == "__main__":
    print(f"--- 🚀 代理已就绪，当前路径: {os.getcwd()} ---")
    while True:
        try:
            query = input("\033[36ms01 >> \033[0m")
            if query.lower() in ('q', 'exit', ''): break
            agent_loop(query)
        except (EOFError, KeyboardInterrupt):
            print("\n再见！...")
            break