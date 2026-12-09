import json
from agent import SupportAgent

TEST_CASES = [
    {
        "id": "TC01_RAG_ErrorCode",
        "query": "My inverter shows Error E04. What does it mean and how do I fix it?",
        "expected_tool": "search_knowledge_base",
    },
    {
        "id": "TC02_Tool_Calculation",
        "query": "How long will a 5 kWh Li-Ion battery last with a 1000W load?",
        "expected_tool": "calculate_battery_backup",
    },
    {
        "id": "TC03_MultiStep_RAG_And_Tool",
        "query": "What is the rated power of CP-5K inverter, and how many hours will a 10 kWh battery run at half its rated load?",
        "expected_tool": "calculate_battery_backup",
    },
    {
        "id": "TC04_EdgeCase_OutOfScope",
        "query": "What is the price of an iPhone 17 in India?",
        "expected_tool": "search_knowledge_base",
    },
    {
        "id": "TC05_EdgeCase_EmptyInput",
        "query": "   ",
        "expected_tool": None,
    },
]


def run_evaluation():
    agent = SupportAgent()
    report = []

    for tc in TEST_CASES:
        res = agent.run(tc["query"])
        called_names = [t["tool"] for t in res["tools_used"]]
        passed = (
            (tc["expected_tool"] is None and res["status"] == "input_error")
            or (tc["expected_tool"] in called_names and res["status"] == "success")
        )
        entry = {
            "id": tc["id"],
            "passed": passed,
            "status": res["status"],
            "tools_called": called_names,
            "answer_preview": res["answer"][:160],
        }
        report.append(entry)
        print(f"[{'PASS' if passed else 'FAIL'}] {tc['id']} | Tools: {called_names}")

    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\nSaved detailed results to test_results.json")


if __name__ == "__main__":
    run_evaluation()
