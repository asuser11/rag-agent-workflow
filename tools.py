from rag_engine import SimpleRAG

# Global RAG reference initialized by the agent
_rag_instance: SimpleRAG | None = None


def bind_rag(rag: SimpleRAG) -> None:
    global _rag_instance
    _rag_instance = rag


def search_knowledge_base(query: str) -> dict:
    """Search technical product manuals using the RAG pipeline for specifications, error codes, or warranty info."""
    if _rag_instance is None:
        return {"status": "error", "message": "Knowledge base not initialized."}

    matches = _rag_instance.retrieve(query, top_k=3)
    if not matches:
        return {"status": "no_match", "matches": []}

    return {"status": "ok", "matches": matches}


def calculate_battery_backup(battery_kwh: float, load_watts: float, efficiency: float = 0.90) -> dict:
    """Estimate backup duration in hours for a Li-Ion battery given capacity in kWh and load in Watts."""
    if battery_kwh <= 0 or load_watts <= 0:
        return {"status": "error", "message": "battery_kwh and load_watts must be positive numbers."}

    usable_wh = battery_kwh * 1000 * efficiency
    hours = round(usable_wh / load_watts, 2)
    return {
        "status": "ok",
        "battery_kwh": battery_kwh,
        "load_watts": load_watts,
        "efficiency": efficiency,
        "estimated_backup_hours": hours,
    }


TOOL_REGISTRY = {
    "search_knowledge_base": search_knowledge_base,
    "calculate_battery_backup": calculate_battery_backup,
}
