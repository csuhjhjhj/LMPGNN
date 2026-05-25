# Dataset

This folder contains the rail transit manufacturing knowledge graph used by LMPGNN.

## File

- `轨道车辆工艺知识.json`: knowledge graph triples for rail transit manufacturing processes.

## Format

Each record is a triple with a head entity, relation, and tail entity:

```json
{
  "subject": "搅拌摩擦焊",
  "predicate": "适用材料",
  "object": "铝合金"
}
```

## Statistics

| Statistic | Value |
| --- | ---: |
| Entities | 7,615 |
| Relations | 513 |
| Triples | 5,603 |

The default split is 70% training, 20% validation, and 10% testing with seed 42.
