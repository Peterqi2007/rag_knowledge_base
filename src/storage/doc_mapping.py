"""
文档映射存储模块
用于维护 doc_id -> {source_file, hierarchy_path, heading_title} 的映射关系
"""
import os
import json
from typing import Dict, List, Any, Optional


class DocMappingStore:
    """
    基于 JSON 文件的轻量 key-value 存储，按 dataset_name 分文件。
    存储路径：{COZE_WORKSPACE_PATH}/doc_mappings/{dataset_name}.json
    """
    
    def __init__(self) -> None:
        workspace_path = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")
        self.base_dir = os.path.join(workspace_path, "doc_mappings")
        # 确保目录存在
        os.makedirs(self.base_dir, exist_ok=True)
    
    def _get_file_path(self, dataset_name: str) -> str:
        """获取映射文件路径"""
        return os.path.join(self.base_dir, f"{dataset_name}.json")
    
    def save_mappings(self, dataset_name: str, mappings: List[Dict[str, Any]]) -> None:
        """
        批量写入映射
        
        Args:
            dataset_name: 数据集名称
            mappings: 映射列表，每个元素包含 doc_id, source_file, hierarchy_path, heading_title
        """
        file_path = self._get_file_path(dataset_name)
        
        # 读取现有映射
        existing: Dict[str, Dict[str, Any]] = {}
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        existing = data
            except (json.JSONDecodeError, IOError):
                existing = {}
        
        # 更新映射
        for mapping in mappings:
            doc_id = mapping.get("doc_id", "")
            if doc_id:
                existing[doc_id] = {
                    "source_file": mapping.get("source_file", ""),
                    "hierarchy_path": mapping.get("hierarchy_path", ""),
                    "heading_title": mapping.get("heading_title", ""),
                }
        
        # 写入文件
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)
    
    def get_by_doc_ids(self, dataset_name: str, doc_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        批量查询映射
        
        Args:
            dataset_name: 数据集名称
            doc_ids: 文档ID列表
            
        Returns:
            dict: doc_id -> {source_file, hierarchy_path, heading_title}
        """
        file_path = self._get_file_path(dataset_name)
        
        if not os.path.exists(file_path):
            return {}
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    return {}
        except (json.JSONDecodeError, IOError):
            return {}
        
        # 筛选需要的 doc_id
        result: Dict[str, Dict[str, Any]] = {}
        for doc_id in doc_ids:
            if doc_id in data:
                result[doc_id] = data[doc_id]
        
        return result
    
    def get_all_mappings(self, dataset_name: str) -> Dict[str, Dict[str, Any]]:
        """
        获取数据集的所有映射
        
        Args:
            dataset_name: 数据集名称
            
        Returns:
            dict: doc_id -> {source_file, hierarchy_path, heading_title}
        """
        file_path = self._get_file_path(dataset_name)
        
        if not os.path.exists(file_path):
            return {}
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except (json.JSONDecodeError, IOError):
            pass
        
        return {}
    
    def get_doc_ids_by_source_keywords(
        self, dataset_name: str, keywords: List[str]
    ) -> List[str]:
        """
        根据来源文件名关键词查找匹配的doc_id列表
        
        Args:
            dataset_name: 数据集名称
            keywords: 关键词列表（任一匹配即可）
            
        Returns:
            list: 匹配的doc_id列表
        """
        all_mappings = self.get_all_mappings(dataset_name)
        if not all_mappings or not keywords:
            return list(all_mappings.keys())
        
        matched_doc_ids: List[str] = []
        for doc_id, meta in all_mappings.items():
            source_file = meta.get("source_file", "")
            # 任一关键词匹配即可
            for kw in keywords:
                if kw and kw in source_file:
                    matched_doc_ids.append(doc_id)
                    break
        
        return matched_doc_ids

    def get_doc_ids_by_heading_keywords(
        self, dataset_name: str, source_keywords: List[str], heading_keywords: List[str]
    ) -> List[str]:
        """
        根据来源文件名关键词 + 标题关键词查找匹配的doc_id列表
        用于精准定位包含特定财务指标（如净利润）的切片
        
        Args:
            dataset_name: 数据集名称
            source_keywords: 来源文件名关键词（任一匹配即可）
            heading_keywords: 标题关键词（任一匹配即可）
            
        Returns:
            list: 同时匹配来源和标题的doc_id列表
        """
        all_mappings = self.get_all_mappings(dataset_name)
        if not all_mappings:
            return []
        
        matched_doc_ids: List[str] = []
        for doc_id, meta in all_mappings.items():
            source_file = meta.get("source_file", "")
            heading_title = meta.get("heading_title", "")
            hierarchy_path = meta.get("hierarchy_path", "")
            if isinstance(hierarchy_path, list):
                hierarchy_str = " ".join(hierarchy_path)
            else:
                hierarchy_str = str(hierarchy_path)
            
            # 来源文件名匹配
            source_matched = False
            for kw in source_keywords:
                if kw and kw in source_file:
                    source_matched = True
                    break
            
            if not source_matched:
                continue
            
            # 标题或层级路径匹配
            for kw in heading_keywords:
                if kw and (kw in heading_title or kw in hierarchy_str):
                    matched_doc_ids.append(doc_id)
                    break
        
        return matched_doc_ids

    def get_source_files(self, dataset_name: str) -> List[str]:
        """
        获取数据集中所有去重的来源文件名
        
        Returns:
            list: 去重的source_file列表
        """
        all_mappings = self.get_all_mappings(dataset_name)
        files: List[str] = []
        seen: set = set()
        for meta in all_mappings.values():
            sf = meta.get("source_file", "")
            if sf and sf not in seen:
                seen.add(sf)
                files.append(sf)
        return files

    def delete_dataset(self, dataset_name: str) -> bool:
        """
        删除数据集的映射文件
        
        Args:
            dataset_name: 数据集名称
            
        Returns:
            bool: 是否删除成功
        """
        file_path = self._get_file_path(dataset_name)
        
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                return True
            except IOError:
                return False
        
        return False
