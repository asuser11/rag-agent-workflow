import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag_engine import SimpleRAG
from tools import TOOL_REGISTRY, bind_rag, search_knowledge_base, calculate_battery_backup

load_dotenv()

SYSTEM_PROMPT = """You are a reliable Technical Support AI Agent.
Rules:
1. Always call `search_knowledge_base` before answering product, error-code, or warranty questions.
2. Call `calculate_battery_backup` whenever the user asks for battery backup time calculations.
3. Never fabricate facts. If the knowledge base returns no match, clearly state that the information is not available in the manual.
4. Keep answers structured, concise, and cite the source file name when using retrieved information.
"""


class SupportAgent:
    def __init__(self, data_dir: str = "data", model_name: str = "gemini-3.5-flash-lite"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY missing. Add it to your .env file.")

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

        self.rag = SimpleRAG(self.client)
        chunk_count = self.rag.load_documents(data_dir)
        bind_rag(self.rag)
        print(f"[Init] Indexed {chunk_count} chunks from '{data_dir}'.")

    def run(self, user_query: str, max_steps: int = 4) -> dict:
        # 1. Input Validation
        cleaned_query = (user_query or "").strip()
        if not cleaned_query:
            return {
                "query": user_query,
                "answer": "Invalid input: please enter a non-empty question.",
                "tools_used": [],
                "status": "input_error",
            }

        contents = [types.Content(role="user", parts=[types.Part.from_text(text=cleaned_query)])]
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[search_knowledge_base, calculate_battery_backup],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )

        tools_used = []

        # 2. Explicit Tool-Calling Loop (easy to trace and debug)
        for step in range(max_steps):
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=config,
            )

            if not response.function_calls:
                return {
                    "query": cleaned_query,
                    "answer": response.text or "No response generated.",
                    "tools_used": tools_used,
                    "status": "success",
                }

            # Append model's tool call request
            contents.append(response.candidates[0].content)

            # Execute requested tools and collect responses
            tool_parts = []
            for fc in response.function_calls:
                fn = TOOL_REGISTRY.get(fc.name)
                args = dict(fc.args) if fc.args else {}
                if fn is None:
                    result = {"status": "error", "message": f"Unknown tool: {fc.name}"}
                else:
                    try:
                        result = fn(**args)
                    except Exception as exc:
                        result = {"status": "error", "message": str(exc)}

                tools_used.append({"step": step + 1, "tool": fc.name, "args": args, "status": result.get("status")})
                tool_parts.append(
                    types.Part.from_function_response(name=fc.name, response={"result": result})
                )

            contents.append(types.Content(role="user", parts=tool_parts))

        return {
            "query": cleaned_query,
            "answer": "Stopped: exceeded maximum tool-calling steps.",
            "tools_used": tools_used,
            "status": "max_steps_reached",
        }


if __name__ == "__main__":
    agent = SupportAgent()
    print("\nType 'exit' to quit.\n")
    while True:
        q = input("User > ")
        if q.strip().lower() in {"exit", "quit"}:
            break
        output = agent.run(q)
        print("\n--- Structured Output ---")
        print(json.dumps(output, indent=2, ensure_ascii=False))
        print("-------------------------\n")
