"""
LLM Entity Description Generator
Uses DeepSeek API to generate semantic descriptions for manufacturing entities.
"""
import os
import json
import time
from typing import List, Dict
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

from config import LLM_CONFIG, CACHE_DIR

# Concurrency settings
CONCURRENT_LIMIT = 30
BATCH_SIZE = 100
MAX_RETRIES = 3
BATCH_DELAY = 1

# Cache directory
DESC_CACHE_DIR = CACHE_DIR / "entity_descriptions"
DESC_CACHE_DIR.mkdir(parents=True, exist_ok=True)


class EntityDescriptionGenerator:
    """Generate rich semantic descriptions for KG entities using LLM"""
    
    def __init__(self, api_key: str = None, base_url: str = None,
                 cache_dir: str = None, domain: str = "轨道车辆制造"):
        if not HAS_REQUESTS:
            raise ImportError("Please install requests: pip install requests")
            
        self.api_key = api_key or LLM_CONFIG["api_key"]
        self.base_url = base_url or LLM_CONFIG["base_url"]
        
        if not self.api_key:
            raise ValueError(
                "DeepSeek API key not set. "
                "Set DEEPSEEK_API_KEY environment variable or pass api_key parameter."
            )
        
        self.cache_dir = Path(cache_dir) if cache_dir else DESC_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.domain = domain
        
        self.cache_file = self.cache_dir / "entity_descriptions.json"
        self.descriptions = self._load_cache()
        print(f"[EntityDescriber] Loaded {len(self.descriptions)} cached descriptions")
    
    def _load_cache(self) -> Dict[str, str]:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return {}
        return {}
    
    def _save_cache(self):
        with open(self.cache_file, 'w', encoding='utf-8') as f:
            json.dump(self.descriptions, f, ensure_ascii=False, indent=2)
    
    def get_system_prompt(self) -> str:
        return f"""你是一位{self.domain}领域的专家。
你的任务是为给定的专业术语生成简洁准确的定义描述。

要求：
1. 描述应该在50-100字之间
2. 使用专业但易懂的语言
3. 包含该术语的核心特征、用途或工艺要点
4. 如果不确定，可以根据字面意思推测

直接返回描述文本，不要有额外格式。"""
    
    def get_user_prompt(self, entity: str) -> str:
        return f"请为以下{self.domain}领域的术语生成定义描述：\n\n术语：{entity}"
    
    def _fetch_description(self, entity: str, retries: int = 0) -> Dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": LLM_CONFIG.get("model_name", "deepseek-chat"),
            "messages": [
                {"role": "system", "content": self.get_system_prompt()},
                {"role": "user", "content": self.get_user_prompt(entity)},
            ],
            "temperature": LLM_CONFIG.get("temperature", 0.7),
            "max_tokens": LLM_CONFIG.get("max_tokens", 200),
            "stream": False
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers, json=payload, timeout=60
            )
            if response.status_code == 200:
                result = response.json()
                description = result['choices'][0]['message']['content'].strip()
                return {"entity": entity, "description": description, "success": True}
            elif response.status_code == 429:
                time.sleep(5)
                if retries < MAX_RETRIES:
                    return self._fetch_description(entity, retries + 1)
            return {"entity": entity, "description": entity, "success": False}
        except Exception as e:
            if retries < MAX_RETRIES:
                time.sleep(2 ** retries)
                return self._fetch_description(entity, retries + 1)
            return {"entity": entity, "description": entity, "success": False}
    
    def generate_descriptions(self, entities: List[str],
                             force_regenerate: bool = False) -> Dict[str, str]:
        """Generate descriptions for a list of entities using thread pool"""
        if force_regenerate:
            entities_to_process = entities
        else:
            entities_to_process = [e for e in entities if e not in self.descriptions]
            cached = len(entities) - len(entities_to_process)
            if cached > 0:
                print(f"[EntityDescriber] Skipping {cached} cached entities")
        
        if not entities_to_process:
            print(f"[EntityDescriber] All {len(entities)} entities cached, no API calls needed")
            return {e: self.descriptions.get(e, e) for e in entities}
        
        print(f"\n[EntityDescriber] Generating descriptions...")
        print(f"  Total: {len(entities)}, Cached: {len(entities) - len(entities_to_process)}, "
              f"To process: {len(entities_to_process)}")
        
        start_time = time.time()
        success_count = 0
        
        with ThreadPoolExecutor(max_workers=CONCURRENT_LIMIT) as executor:
            for i in range(0, len(entities_to_process), BATCH_SIZE):
                batch = entities_to_process[i:i + BATCH_SIZE]
                futures = {executor.submit(self._fetch_description, e): e for e in batch}
                
                for future in tqdm(as_completed(futures), total=len(batch), 
                                   desc=f"  Batch {i//BATCH_SIZE+1}"):
                    result = future.result()
                    if result['success']:
                        self.descriptions[result['entity']] = result['description']
                        success_count += 1
                
                self._save_cache()
                if i + BATCH_SIZE < len(entities_to_process):
                    time.sleep(BATCH_DELAY)
        
        elapsed = time.time() - start_time
        print(f"\n[EntityDescriber] Done: {success_count}/{len(entities_to_process)} "
              f"in {elapsed:.1f}s")
        
        return {e: self.descriptions.get(e, e) for e in entities}


if __name__ == "__main__":
    test_entities = ["激光焊接", "铝合金车体", "转向架", "搅拌摩擦焊"]
    generator = EntityDescriptionGenerator()
    descriptions = generator.generate_descriptions(test_entities)
    for entity, desc in descriptions.items():
        print(f"\n[{entity}] {desc}")
