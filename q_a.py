#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import time
import requests
import re
from typing import Dict, List, Any
from dotenv import load_dotenv
from py2neo import Graph
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
import argparse
import numpy as np

# 尝试导入sentence_transformers，如果失败则给出提示
try:
    from sentence_transformers import SentenceTransformer, util
except ImportError:
    print("=" * 80)
    print("警告: sentence-transformers 库未安装。语义相似度计算将不可用。")
    print("请运行: pip install sentence-transformers")
    print("=" * 80)
    SentenceTransformer = None
    util = None

# 加载环境变量
load_dotenv()
console = Console()


class OllamaConnectionError(Exception):
    """自定义异常，用于表示Ollama连接失败"""
    pass


class Neo4jRAGSystem:
    """中国古代书画问答系统 (优先使用Ollama直接回答)"""

    BUDGET_MODES = {
        "详细": {
            "entity_limit": 5, "relation_limit": 20, "top_k_triples": 10,
        },
        "标准": {
            "entity_limit": 3, "relation_limit": 15, "top_k_triples": 7,
        }
    }

    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                 ollama_model: str = "qwen2.5:7b", enable_multi_hop: bool = True,
                 search_budget_mode: str = "标准", ollama_host: str = None):
        """初始化书画问答系统"""
        self.console = console
        self.ollama_model = ollama_model
        self.ollama_host = ollama_host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.ollama_available = False  # 标记Ollama是否可用

        if search_budget_mode not in self.BUDGET_MODES:
            self.console.print(
                f"[bold red]警告：未知的搜索预算模式 '{search_budget_mode}'。将使用默认的 '标准' 模式。[/bold red]")
            search_budget_mode = "标准"
        self.search_budget = self.BUDGET_MODES[search_budget_mode]
        self.enable_multi_hop = enable_multi_hop

        self.console.print(f"搜索预算模式: [bold magenta]{search_budget_mode}[/bold magenta]")
        self.console.print(f"Ollama模型: [bold cyan]{ollama_model}[/bold cyan]")
        self.console.print(f"Ollama服务地址: [bold cyan]{self.ollama_host}[/bold cyan]")

        with self.console.status("[bold green]正在初始化中国古代书画问答系统...", spinner="dots"):
            try:
                self.console.print("连接Neo4j数据库...", style="blue")
                self.graph = Graph(neo4j_uri, auth=(neo4j_user, neo4j_password))
                self.console.print("Neo4j数据库连接成功", style="green")
            except Exception as e:
                self.console.print(f"Neo4j连接失败: {e}", style="bold red")
                raise

            # 测试Ollama连接
            self._test_ollama_connection()

            if not self.ollama_available:
                self.console.print("[bold yellow]⚠ Ollama不可用，将回退到知识图谱查询模式[/bold yellow]")

                try:
                    self.ENTITY_TYPES = [record["label"] for record in self.graph.run("CALL db.labels()")]
                    self.RELATION_TYPES = [record["relationshipType"] for record in
                                           self.graph.run("CALL db.relationshipTypes()")]
                    self.console.print("✅ 动态获取实体和关系类型成功", style="green")
                except Exception:
                    self.console.print("⚠ 无法动态获取类型，将使用预定义列表", style="yellow")
                    self.ENTITY_TYPES = ['Artwork', 'Artist', 'Dynasty', 'Style', 'Collection', 'Seal', 'Inscription',
                                         'Person']
                    self.RELATION_TYPES = ['CREATED_BY', 'PART_OF', 'LIVED_IN', 'HAS_STYLE', 'STORED_IN', 'HAS_SEAL',
                                           'OWNED_BY', 'HAS_INSCRIPTION', 'WRITTEN_BY']

                if SentenceTransformer:
                    try:
                        self.embedding_model = SentenceTransformer('moka-ai/m3e-base')
                        self.console.print("语义相似度模型 (m3e-base) 加载成功", style="green")
                    except Exception as e:
                        self.console.print(f"❌ 语义相似度模型加载失败: {e}", style="bold red")
                        self.embedding_model = None
                else:
                    self.embedding_model = None
                    self.console.print("语义相似度模型未加载", style="yellow")

                self.entity_extraction_prompt = self._get_entity_extraction_prompt()

            self.console.print("中国古代书画问答系统初始化完成!", style="bold green")

    def _test_ollama_connection(self):
        """测试Ollama连接"""
        try:
            self.console.print("测试Ollama连接...", style="blue")
            ollama_url = f"{self.ollama_host}/api/tags"
            response = requests.get(ollama_url, timeout=10)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [model.get('name', '未知') for model in models]
                self.console.print(f"Ollama连接成功，可用模型: {', '.join(model_names)}", style="green")
                self.ollama_available = True

                # 测试模型是否能正常响应
                test_prompt = "你好，请回复'连接测试成功'"
                try:
                    test_response = requests.post(
                        f"{self.ollama_host}/api/generate",
                        json={"model": self.ollama_model, "prompt": test_prompt, "stream": False},
                        timeout=15
                    )
                    if test_response.status_code == 200:
                        self.console.print(f"Ollama模型 '{self.ollama_model}' 响应正常", style="green")
                    else:
                        self.console.print(f"模型测试响应状态码: {test_response.status_code}", style="yellow")
                except Exception as e:
                    self.console.print(f"模型测试失败: {e}", style="yellow")
            else:
                self.console.print(f"Ollama连接测试返回状态码: {response.status_code}", style="red")
                self.ollama_available = False
        except requests.exceptions.ConnectionError:
            self.console.print(f"无法连接到Ollama服务 ({self.ollama_host})", style="bold red")
            self.console.print("请确保Ollama正在运行且地址正确", style="yellow")
            self.ollama_available = False
        except Exception as e:
            self.console.print(f"Ollama连接测试失败: {e}", style="red")
            self.ollama_available = False

    def _get_entity_extraction_prompt(self) -> str:
        return f"""
        你是一个专业的中国古代书画实体关系抽取助手。你的任务是从用户关于中国古代书画的问题中提取关键实体。

        可识别的实体类型: {self.ENTITY_TYPES}

        请仅提取文本中明确提到的实体。你的输出必须是严格的JSON格式，并用Markdown的json代码块包裹，只包含一个 "entities" 键。

        ### ⚠️ 重要指令
        1. 必须使用 "title" 作为实体名称的键。禁止使用 "name"。
        2. 实体类型必须从以下列表中选择: {self.ENTITY_TYPES}

        实体格式: {{"title": "实体名称", "type": "实体类型"}}

        示例:
        输入: 《清明上河图》的作者是谁？
        输出:
        ```json
        {{
          "entities": [
            {{"title": "清明上河图", "type": "Artwork"}}
          ]
        }}
        ```

        请严格按照此格式输出，不要添加任何解释。
        """

    def _get_direct_answer_prompt(self) -> str:
        """直接回答问题的提示词"""
        return """
        你是一个专业的中国古代书画问答助手，知识渊博、严谨且富有文采。
        请用专业、准确、结构化的中文回答用户关于中国古代书画的问题。

        **重要格式要求**:
        1. **使用Markdown格式**: 请使用Markdown格式来美化回答，包括标题、列表、加粗等
        2. **结构清晰**: 使用分级标题(###)来组织不同部分
        3. **美观列表**: 使用有序列表(1., 2., 3.)或无序列表(-)来展示多项内容
        4. **适当空行**: 在段落、标题和列表之间添加适当的空行
        5. **专业术语**: 使用专业的书画术语（如朝代、技法、风格等）
        6. **优雅表达**: 语言要流畅，符合中文语境，可适当带有一些书卷气

        **回答格式示例**:
        ### 张大千的艺术成就
        张大千是20世纪中国画坛的重要画家之一，他在山水、花鸟、人物等多个领域均有卓越成就。

        ### 代表作品
        1. **《爱痕湖》** - 1968年作于美国加州，描绘了南美安第斯山脉的风光
        2. **《庐山图》** - 创作风格融合中西技法，展现了庐山的雄奇秀丽
        3. **《墨荷图》** - 擅用水墨技巧表现荷花，尤显其高超技艺

        ### 艺术特点
        - **创新精神**: 融合中西绘画技法
        - **技法全面**: 山水、花鸟、人物均有建树
        - **市场价值**: 作品在拍卖市场上屡创天价

        请按照这种清晰美观的格式来组织你的回答。
        """

    def _format_ollama_response(self, content: str) -> str:
        """
        格式化Ollama返回的文本，使其更美观
        """
        if not content:
            return content

        # 1. 清理多余的空白字符
        content = content.strip()

        # 2. 替换常见的格式问题
        replacements = {
            '**\n**': '\n\n',  # 修复加粗换行问题
            '**-**': ' - ',  # 修复加粗和破折号连在一起的问题
            '**：**': '：',  # 修复加粗冒号问题
            '**：': '：',  # 修复不对称的加粗
            '**。': '。',  # 修复句号前的加粗
            '**，': '，',  # 修复逗号前的加粗
            '**！': '！',  # 修复感叹号前的加粗
            '**？': '？',  # 修复问号前的加粗
            '### ': '\n### ',  # 确保标题前有换行
            '## ': '\n## ',
            '# ': '\n# ',
            '**\n': '**\n\n',  # 加粗后添加空行
            '\n###': '\n\n###',  # 标题前添加空行
            '###\n': '###\n\n',  # 标题后添加空行
            '\n1. ': '\n\n1. ',  # 列表前添加空行
            '\n2. ': '\n\n2. ',
            '\n3. ': '\n\n3. ',
            '\n4. ': '\n\n4. ',
            '\n5. ': '\n\n5. ',
            '\n6. ': '\n\n6. ',
            '\n7. ': '\n\n7. ',
            '\n8. ': '\n\n8. ',
            '\n9. ': '\n\n9. ',
            '\n10. ': '\n\n10. ',
            '\n- ': '\n\n- ',  # 无序列表前添加空行
            '\n* ': '\n\n* ',
        }

        for old, new in replacements.items():
            content = content.replace(old, new)

        # 3. 确保每个段落之间有适当的间距
        lines = content.split('\n')
        formatted_lines = []
        skip_next = False

        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                if formatted_lines and formatted_lines[-1]:  # 避免连续空行
                    formatted_lines.append('')
                continue

            # 检查是否为标题
            is_title = line.startswith('###') or line.startswith('##') or line.startswith('#')
            is_list_item = re.match(r'^\d+\.\s', line) or line.startswith('- ') or line.startswith('* ')

            # 如果是标题，前面添加空行（除非是第一个元素）
            if is_title and formatted_lines and formatted_lines[-1]:
                formatted_lines.append('')

            # 如果是列表项，前面添加空行（如果前一行不是列表）
            if is_list_item and formatted_lines and formatted_lines[-1] and not re.match(r'^\d+\.\s',
                                                                                         formatted_lines[-1]) and not \
            formatted_lines[-1].startswith(('- ', '* ')):
                formatted_lines.append('')

            formatted_lines.append(line)

        # 4. 清理开头和结尾的空行
        while formatted_lines and not formatted_lines[0]:
            formatted_lines.pop(0)
        while formatted_lines and not formatted_lines[-1]:
            formatted_lines.pop()

        # 5. 合并处理好的行
        result = '\n'.join(formatted_lines)

        # 6. 最后再做一些全局替换
        result = re.sub(r'\n{3,}', '\n\n', result)  # 替换3个以上连续空行为2个

        return result

    def call_ollama_direct_answer(self, question: str) -> str:
        """直接调用Ollama回答问题"""
        try:
            ollama_url = f"{self.ollama_host}/api/chat"
            self.console.print(f"[dim]正在调用Ollama直接回答问题...[/dim]")

            response = requests.post(
                ollama_url,
                json={
                    "model": self.ollama_model,
                    "messages": [
                        {"role": "system", "content": self._get_direct_answer_prompt()},
                        {"role": "user", "content": question}
                    ],
                    "stream": False,
                    "options": {"temperature": 0.7}
                },
                timeout=120
            )

            if response.status_code != 200:
                self.console.print(f"[red]Ollama返回错误状态码: {response.status_code}[/red]")
                raise OllamaConnectionError(f"Ollama返回 {response.status_code}")

            result = response.json()
            content = result.get("message", {}).get("content", "")

            if not content:
                self.console.print("[yellow]⚠ Ollama返回了空内容[/yellow]")
                raise OllamaConnectionError("Ollama返回了空内容")

            # 格式化处理回答内容
            formatted_content = self._format_ollama_response(content)
            return formatted_content

        except requests.exceptions.ConnectionError as e:
            self.console.print(f"[bold red]无法连接到Ollama服务 ({self.ollama_host})[/bold red]")
            raise OllamaConnectionError(f"连接失败: {e}")
        except requests.exceptions.Timeout:
            self.console.print(f"[bold red]Ollama请求超时[/bold red]")
            raise OllamaConnectionError("请求超时")
        except Exception as e:
            self.console.print(f"[red]Ollama调用出错: {e}[/red]")
            raise OllamaConnectionError(f"调用失败: {e}")

    def answer_question(self, question: str) -> str:
        try:
            self.console.print(Panel(f"[bold]问题[/bold]: {question}", title="中国古代书画问答", border_style="cyan"))

            # 优先使用Ollama直接回答问题
            if self.ollama_available:
                self.console.print("[bold green]✅ Ollama可用，优先使用Ollama回答问题[/bold green]")
                with self.console.status("[bold green]Ollama正在思考...", spinner="dots"):
                    try:
                        answer = self.call_ollama_direct_answer(question)
                        self.console.print(Panel(Markdown(answer), title="Ollama回答", border_style="green"))
                        return answer
                    except OllamaConnectionError as e:
                        self.console.print(f"[yellow]⚠ Ollama回答失败: {e}[/yellow]")
                        self.console.print("[yellow]回退到知识图谱查询模式...[/yellow]")
                        self.ollama_available = False  # 标记为不可用
            else:
                self.console.print("[bold yellow]⚠ Ollama不可用，使用知识图谱查询[/bold yellow]")

            # 回退到知识图谱查询
            return self._answer_with_knowledge_graph(question)

        except Exception as e:
            error_msg = f"系统处理时出现严重错误: {e}"
            self.console.print(Panel(error_msg, title="错误", border_style="bold red"))
            import traceback
            self.console.print(f"[red]详细错误信息:\n{traceback.format_exc()}[/red]")
            return error_msg

    def _answer_with_knowledge_graph(self, question: str) -> str:
        """使用知识图谱回答问题"""
        self.console.print("[bold blue]正在使用知识图谱查询...[/bold blue]")

        # 1. 提取实体
        extraction_result = self.extract_entities_relations(question)

        # 2. 查询知识图谱
        knowledge = self.query_neo4j(question, extraction_result.get("entities", []))

        # 3. 检查是否有信息
        has_knowledge = knowledge['entity_properties'] or knowledge['related_triples']

        if not has_knowledge:
            self.console.print("[yellow]⚠ 知识图谱中未找到相关信息。[/yellow]")
            return "抱歉，我在知识图谱中未能找到关于这个问题的相关信息。"

        # 4. 生成基于知识图谱的回答
        answer = self._generate_knowledge_based_answer(question, knowledge)
        self.console.print(Panel(Markdown(answer), title="知识图谱回答", border_style="yellow"))
        return answer

    def extract_entities_relations(self, text: str) -> Dict:
        self.console.print(Panel(f"[bold blue]问题分析[/bold blue]：\n{text}", border_style="blue"))
        with self.console.status("[bold green]正在分析问题，提取实体...", spinner="dots"):
            try:
                # 简单的基于规则的实体提取
                return self._simple_entity_extraction(text)
            except Exception as e:
                self.console.print(f"[red]实体抽取出错: {e}[/red]", style="bold red")
                return {"entities": []}

    def _simple_entity_extraction(self, text: str) -> Dict:
        """简单的基于规则的实体提取"""
        entities = []

        # 提取可能的画作名称（带《》的）
        artwork_pattern = r'《([^》]+)》'
        artworks = re.findall(artwork_pattern, text)
        for artwork in artworks:
            entities.append({"title": artwork, "type": "Artwork"})

        # 提取可能的朝代
        dynasty_keywords = ['唐代', '唐朝', '宋代', '宋朝', '元代', '元朝', '明代', '明朝',
                            '清代', '清朝', '唐', '宋', '元', '明', '清', '五代', '魏晋', '秦汉']
        for dynasty in dynasty_keywords:
            if dynasty in text:
                entities.append({"title": dynasty, "type": "Dynasty"})

        # 提取可能的画家/作者关键词
        artist_keywords = ['画家', '作者', '张择端', '唐寅', '文徵明', '徐渭', '八大山人',
                           '齐白石', '徐悲鸿', '吴昌硕', '黄公望', '王羲之', '颜真卿']
        for keyword in artist_keywords:
            if keyword in text:
                entities.append({"title": keyword, "type": "Artist"})

        # 提取风格关键词
        style_keywords = ['山水画', '水墨画', '工笔画', '写意画', '青绿山水', '文人画', '花鸟画']
        for keyword in style_keywords:
            if keyword in text:
                entities.append({"title": keyword, "type": "Style"})

        self._display_extraction_results(entities)
        return {"entities": entities}

    def _display_extraction_results(self, entities: List[Dict]):
        if not entities:
            self.console.print("[yellow]未从问题中提取到明确的实体。[/yellow]")
            return

        entity_table = Table(title="提取的书画实体", show_header=True, header_style="bold green")
        entity_table.add_column("实体名称", style="cyan")
        entity_table.add_column("实体类型", style="magenta")
        for entity in entities:
            entity_name = entity.get("title") or entity.get("name") or "未知"
            entity_type = entity.get("type", "未知")
            entity_table.add_row(entity_name, entity_type)

        self.console.print(entity_table)

    def query_neo4j(self, question: str, entities: List[Dict]) -> Dict:
        self.console.print(Panel("[bold green]知识图谱查询[/bold green]", border_style="green"))
        result = {"entity_properties": [], "related_triples": []}

        if not entities:
            self.console.print("[yellow]⚠ 无明确实体，尝试执行宽泛搜索。[/yellow]")
            return result

        with self.console.status("[bold blue]正在查询书画知识图谱...", spinner="dots"):
            all_triples = []
            queried_entities = set()

            for entity in entities:
                # 获取实体名称
                entity_title = entity.get("title") or entity.get("name")

                if not entity_title:
                    continue

                if entity_title in queried_entities:
                    continue

                queried_entities.add(entity_title)
                self.console.print(f"查询实体: [cyan]{entity_title}[/cyan]")

                # 1. 获取实体本身属性
                query_props = "MATCH (n {title: $entity_title}) RETURN n LIMIT 1"
                try:
                    node_data = self.graph.run(query_props, entity_title=entity_title).data()
                except Exception as e:
                    self.console.print(f"[red]查询实体属性失败: {e}[/red]")
                    node_data = []

                if node_data:
                    record = node_data[0]
                    node = record['n']
                    node_properties = dict(node)

                    if 'title' not in node_properties:
                        node_properties['title'] = entity_title

                    result["entity_properties"].append(
                        {"title": entity_title, "properties": node_properties, "labels": list(node.labels)})

                    self.console.print(f"[green]✅ 找到实体: {entity_title}[/green]")
                else:
                    self.console.print(f"[yellow]⚠ 未找到实体: {entity_title}[/yellow]")

                # 2. 获取与实体直接相关的三元组
                query_relations = """
                    MATCH (s)-[r]->(t)
                    WHERE s.title = $entity_title OR t.title = $entity_title
                    RETURN s.title as source, type(r) as relation, t.title as target, 
                           labels(s) as s_labels, labels(t) as t_labels
                    LIMIT 20
                """

                try:
                    triples = self.graph.run(query_relations, entity_title=entity_title).data()
                except Exception as e:
                    self.console.print(f"[red]查询关系失败: {e}[/red]")
                    triples = []

                for t in triples:
                    source_title = t.get('source')
                    target_title = t.get('target')
                    relation = t.get('relation')

                    if source_title and target_title and relation:
                        all_triples.append({
                            "source": {"name": source_title, "labels": t.get('s_labels', [])},
                            "relation": relation,
                            "target": {"name": target_title, "labels": t.get('t_labels', [])}
                        })

            result["related_triples"] = all_triples[:10]  # 限制数量

        self.console.print(
            f"知识图谱查询完成: 找到 {len(result['entity_properties'])} 个实体属性, {len(result['related_triples'])} 个关系。",
            style="bold green")

        return result

    def _generate_knowledge_based_answer(self, question: str, knowledge: Dict) -> str:
        """基于知识图谱信息生成回答"""
        answer_parts = ["### 查询结果"]

        if knowledge['entity_properties']:
            answer_parts.append("#### 实体信息")
            for entity in knowledge['entity_properties']:
                title = entity['title']
                props = entity['properties']

                info_parts = []
                if 'description' in props and props['description']:
                    desc = props['description']
                    if len(desc) > 300:
                        desc = desc[:300] + "..."
                    info_parts.append(desc)

                if 'author' in props and props['author']:
                    info_parts.append(f"**作者**：{props['author']}")

                if 'dynasty' in props and props['dynasty']:
                    info_parts.append(f"**朝代**：{props['dynasty']}")

                if 'style' in props and props['style']:
                    info_parts.append(f"**风格**：{props['style']}")

                if 'date' in props and props['date']:
                    info_parts.append(f"**创作时间**：{props['date']}")

                if info_parts:
                    answer_parts.append(f"**{title}**：" + "；".join(info_parts))
                answer_parts.append("")  # 添加空行

        if knowledge['related_triples']:
            answer_parts.append("#### 相关关系")
            for triple in knowledge['related_triples'][:5]:
                source = triple['source']['name']
                relation = triple['relation']
                target = triple['target']['name']

                relation_display = {
                    'CREATED_BY': '创作于',
                    'PART_OF': '属于',
                    'HAS_STYLE': '具有风格',
                    'HAS_SEAL': '有印章',
                    'HAS_INSCRIPTION': '有题跋'
                }.get(relation, relation)

                answer_parts.append(f"- {source} {relation_display} {target}")
            answer_parts.append("")  # 添加空行

        answer_parts.append("*注：此回答基于知识图谱中的结构化信息生成。*")

        # 格式化回答
        formatted_answer = '\n'.join(answer_parts)
        return self._format_ollama_response(formatted_answer)

    def test_database_connection(self):
        """测试数据库连接和内容"""
        self.console.print("[bold yellow]测试数据库连接和内容...[/bold yellow]")

        # 测试1: 查询节点数量
        try:
            query = "MATCH (n) RETURN count(n) as total"
            result = self.graph.run(query).data()
            total_nodes = result[0]['total']
            self.console.print(f"[green]✅ 数据库中共有 {total_nodes} 个节点[/green]")
        except Exception as e:
            self.console.print(f"[red]❌ 查询节点总数失败: {e}[/red]")

        # 测试2: 查询Artwork节点
        try:
            query = "MATCH (n:Artwork) RETURN n.title as title LIMIT 10"
            results = self.graph.run(query).data()
            if results:
                self.console.print(f"[green]✅ 找到 {len(results)} 个作品:[/green]")
                for r in results:
                    self.console.print(f"  - {r['title']}")
            else:
                self.console.print("[yellow]⚠ 未找到任何Artwork节点[/yellow]")
        except Exception as e:
            self.console.print(f"[red]❌ 查询Artwork失败: {e}[/red]")


def main():
    parser = argparse.ArgumentParser(description="中国古代书画问答系统")
    parser.add_argument("--neo4j_uri", type=str, default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--neo4j_user", type=str, default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument("--neo4j_password", type=str, default=os.getenv("NEO4J_PASSWORD"))
    parser.add_argument("--ollama_model", type=str, default=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"), help="Ollama模型")
    parser.add_argument("--ollama_host", type=str, default=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
                        help="Ollama服务地址")
    parser.add_argument("--search_budget", type=str, default="标准", choices=["详细", "标准"])
    parser.add_argument("--test_db", action="store_true", help="测试数据库连接")
    args = parser.parse_args()

    if not args.neo4j_password:
        console.print("[bold red]错误: Neo4j 密码未设置。请通过 --neo4j_password 参数或 .env 文件提供。[/bold red]")
        return

    console.print(Panel("[bold cyan]中国古代书画问答系统[/bold cyan]\n传承中华文化，弘扬书画艺术", border_style="cyan",
                        title="欢迎"))

    try:
        rag_system = Neo4jRAGSystem(
            neo4j_uri=args.neo4j_uri,
            neo4j_user=args.neo4j_user,
            neo4j_password=args.neo4j_password,
            ollama_model=args.ollama_model,
            ollama_host=args.ollama_host,
            search_budget_mode=args.search_budget
        )

        # 明确显示Ollama状态
        if rag_system.ollama_available:
            console.print("[bold green]✓ Ollama服务可用，将优先使用Ollama回答问题[/bold green]")
        else:
            console.print("[bold yellow]⚠ Ollama服务不可用，将使用知识图谱查询[/bold yellow]")

        # 如果指定了测试数据库，运行测试
        if args.test_db:
            rag_system.test_database_connection()
            return

    except Exception as e:
        console.print(f"系统初始化失败，请检查配置。错误: {e}")
        import traceback
        console.print(f"[red]详细错误信息:\n{traceback.format_exc()}[/red]")
        return

    console.print("输入 'exit' 或 'quit' 结束对话。", style="blue")
    while True:
        try:
            question = console.input("\n[bold]请输入您的问题：[/bold]")
            if question.lower() in ['exit', 'quit', '退出']:
                console.print("感谢使用！再见！", style="bold cyan")
                break
            if not question.strip():
                continue
            rag_system.answer_question(question)
        except KeyboardInterrupt:
            console.print("\n\n感谢使用！再见！", style="bold cyan")
            break
        except Exception as e:
            console.print(f"❌ 系统运行时发生错误: {e}", style="bold red")


if __name__ == "__main__":
    main()