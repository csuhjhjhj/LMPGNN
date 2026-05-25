# Supplementary Data

This folder contains supplementary files released with the LMPGNN code.

## Files

- `轨道车辆工艺知识.json`: copy of the rail transit manufacturing knowledge graph dataset.
- `entity_descriptions.json`: entity-level semantic descriptions used for semantic initialization.

The descriptions can be regenerated with `llm_entity_describer.py` when a valid DeepSeek API key is available. The released file is provided so that readers can reproduce the semantic initialization without issuing new LLM API calls.
