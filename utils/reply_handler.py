"""
回复处理器模块
负责调用AI生成回复

作者: Him666233
版本: V1.2.3.hotfix.2

v1.2.0 更新：
- 改用 event.request_llm() 替代 provider.text_chat()，支持其他插件的钩子注入
- 添加标记机制，让 main.py 的 on_llm_request 钩子能识别并处理上下文
"""

from astrbot.api.all import *
from astrbot.api.event import AstrMessageEvent
from .ai_error_formatter import format_ai_error
from astrbot.core.provider.entities import ProviderRequest

# 详细日志开关（与 main.py 同款方式：单独用 if 控制）
DEBUG_MODE: bool = False

# 🆕 v1.2.0: 标记键名，用于标识请求来自本插件
PLUGIN_REQUEST_MARKER = "_group_chat_plus_request"
# 🆕 v1.2.0: 存储插件自定义上下文的键名
PLUGIN_CUSTOM_CONTEXTS = "_group_chat_plus_contexts"
# 🆕 v1.2.0: 存储插件自定义系统提示词的键名
PLUGIN_CUSTOM_SYSTEM_PROMPT = "_group_chat_plus_system_prompt"
# 🆕 v1.2.0: 存储插件自定义 prompt 的键名
PLUGIN_CUSTOM_PROMPT = "_group_chat_plus_prompt"
# 🆕 v1.2.0: 存储图片 URL 列表的键名
PLUGIN_IMAGE_URLS = "_group_chat_plus_image_urls"
# 🔧 存储插件自身的工具集（ToolSet），用于在 on_llm_request 钩子中恢复
PLUGIN_FUNC_TOOL = "_group_chat_plus_func_tool"
# 🔧 存储当前用户消息原文（短字符串），用于向量检索类插件（如 livingmemory）的记忆召回
# event.request_llm() 的 prompt 参数传此短字符串，其他插件做向量检索时用的是短消息而不是完整历史
# group_chat_plus 自身的 on_llm_request 钩子（priority=-1，最后执行）再把 req.prompt 换回完整 full_prompt
PLUGIN_CURRENT_MESSAGE = "_group_chat_plus_current_message"
# 🔧 存储工具提醒开关，仅控制提醒文本注入，不影响实际工具调用
PLUGIN_ENABLE_TOOLS_REMINDER = "_group_chat_plus_enable_tools_reminder"
# 🔧 存储工具提醒的人格过滤开关，仅用于提醒展示层
PLUGIN_TOOLS_REMINDER_PERSONA_FILTER = "_group_chat_plus_tools_reminder_persona_filter"
# 🔧 存储工具提醒的人格白名单（可选），用于避免 on_llm_request 重复查询
PLUGIN_ALLOWED_TOOL_NAMES = "_group_chat_plus_allowed_tool_names"
# 🆕 v1.2.2-hotfix.1: 存储插件静态系统指令，由 on_llm_request 追加到 system_prompt 末尾，
# 提高 system prompt 缓存命中率（整块缓存，不依赖前缀匹配）
PLUGIN_CUSTOM_STATIC_INSTRUCTIONS = "_group_chat_plus_static_instructions"


class ReplyHandler:
    """
    回复处理器

    主要功能：
    1. 构建回复提示词
    2. 调用AI生成回复
    3. 检测是否已被其他插件处理
    """

    # 系统回复提示词
    # 🔧 v1.2.0: 调整提示词位置引用（从"上方/上述"改为"下方"），配合缓存友好的拼接顺序
    SYSTEM_REPLY_PROMPT = """你正在群聊中回复。沿用当前人格，根据眼前的话题自然说话。
结合消息顺序、引用和 @ 指向理解上下文，区分各人的发言与自己的回复。
图片、表情包与转发内容都用于理解对方的意思；需要时使用工具，缺少信息时如实说明。
当前消息后附带的追加消息发生在这次回复之前。"""

    # 系统回复提示词的结束指令（单独分离，用于插入自定义提示词）
    SYSTEM_REPLY_PROMPT_ENDING = "\n请开始回复：\n"

    @staticmethod
    async def generate_reply(
        event: AstrMessageEvent,
        context: Context,
        formatted_message: str,
        extra_prompt: str,
        prompt_mode: str = "append",
        image_urls: list = None,
        audio_urls: list = None,
        include_sender_info: bool = True,
        include_timestamp: bool = True,
        history_messages: list = None,
        conversation_fatigue_info: dict = None,
        enable_tools_reminder: bool = False,
        tools_reminder_persona_filter: bool = False,
        allowed_tool_names: list | None = None,
        pending_cooldown_context: dict | None = None,
        single_at_message_context: dict | None = None,
        smart_batch_reply_hint: str = "",
    ) -> ProviderRequest:
        """
        生成AI回复

        Args:
            event: 消息事件
            context: Context对象
            formatted_message: 格式化后的完整消息（含上下文、记忆、工具等）
            extra_prompt: 用户自定义补充提示词
            prompt_mode: 提示词模式，append=拼接，override=覆盖
            image_urls: 图片URL列表（用于多模态AI）
            include_sender_info: 是否包含发送者信息（默认为True）
            include_timestamp: 是否包含时间戳（默认为True）
            history_messages: 历史消息列表（AstrBotMessage对象列表，用于构建contexts）
            conversation_fatigue_info: 对话疲劳信息（用于生成收尾话语提示）

        Returns:
            ProviderRequest对象
        """
        # 默认值初始化
        if image_urls is None:
            image_urls = []
        if audio_urls is None:
            audio_urls = []
        # 如果history_messages为None，初始化为空列表
        if history_messages is None:
            history_messages = []

        # 🔧 v1.2.2-hotfix.1: 不再构建 contexts 数组，改为全部依赖 full_prompt 文本传递历史上下文。
        # 原因：群聊中所有非 bot 消息都被标为 role="user"，LLM 在结构层面无法区分
        # 不同用户的发言，导致消息密集时 AI 混淆发送者身份。
        # full_prompt（由 format_context_for_ai() 生成）已包含完整历史且每条消息
        # 都标注了发送者名字和 ID，足以让 AI 正确区分多人对话。
        # 此改动与 DecisionAI、主动对话 AI 的调用方式一致（它们均使用 contexts=[]）。
        contexts = []

        try:
            # 🆕 提取当前发送者信息，用于强化识别（仅在开启 include_sender_info 时添加）
            sender_emphasis = ""
            sender_id = event.get_sender_id()
            sender_name = event.get_sender_name()
            if include_sender_info:
                if sender_name:
                    sender_emphasis = (
                        f"\n\n[系统信息-当前对话对象] {sender_name}（ID:{sender_id}）\n"
                        f"注意：历史中有多个用户发言，你是和 {sender_name} 在对话，围绕ta的话题展开回复。\n"
                    )
                else:
                    sender_emphasis = (
                        f"\n\n[系统信息-当前对话对象] 用户ID:{sender_id}\n"
                        f"注意：历史中有多个用户发言，你是和该用户在对话，围绕ta的话题展开回复。\n"
                    )

            # 🆕 v1.2.0: 构建对话疲劳收尾提示（当启用疲劳机制且需要收尾时）
            fatigue_closing_prompt = ""
            pending_reply_hint = ""
            single_at_message_reply_hint = ""
            smart_batch_reply_hint_text = (smart_batch_reply_hint or "").strip()
            pending_cooldown_context = pending_cooldown_context or {}
            single_at_message_context = single_at_message_context or {}
            if pending_cooldown_context:
                if pending_cooldown_context.get("same_sender_recent_unanswered"):
                    pending_reply_hint = (
                        "\n\n[系统提示-最近对话未接上]\n"
                        "当前这个人刚刚有一条消息你没有接上。请优先参考最近的上下文，尤其注意 ta 自己最近说了什么。\n"
                        "这次 ta 可能是在继续刚才的话，也可能只是重新叫你。\n"
                        "如果上下文已经足够明确，就自然接上；如果仍不明确，再自然地问一句怎么了、什么意思之类的。\n"
                        "如果最近没接上的人不是当前对话对象本人，不要强行替别人续话。\n"
                    )
                elif pending_cooldown_context.get("same_user_active_released"):
                    pending_reply_hint = (
                        "\n\n[系统提示-重新接入]\n"
                        "当前这个人刚刚重新直接叫你了。先看最近上下文，优先理解 ta 为什么又来找你。\n"
                    )

            if single_at_message_context:
                recent_summary = (
                    single_at_message_context.get("recent_summary") or ""
                ).strip()
                summary_block = (
                    "以下是你收到这个单独的、不包含任何信息的 @ 消息之前，群里最近几条可供参考的消息：\n"
                    f"{recent_summary}\n"
                    if recent_summary
                    else ""
                )
                if single_at_message_context.get("mode") == "same_user_recent":
                    single_at_message_reply_hint = (
                        "\n\n[系统提示-单独无信息@消息上下文提醒]\n"
                        "当前这个单独@你、但没有附带其他内容的人，和你最近一次明确回复的对象是同一个人，"
                        "而且距离那次回复还不算远。ta 可能是想继续刚才的话题，也可能只是把你叫出来，"
                        "或者想让你结合最近上下文自己判断。\n"
                        f"{summary_block}"
                        "请优先参考最近上下文，但不要强行续话；如果你仍然不确定 ta 想表达什么，就自然地回一句“怎么了”“？”之类的话。"
                    )
                else:
                    single_at_message_reply_hint = (
                        "\n\n[系统提示-单独无信息@消息上下文提醒]\n"
                        "当前这个人单独@了你，但没有附带其他内容。ta 可能是想让你看看最近上下文，"
                        "也可能只是把你叫出来，或者想让你自己判断眼前的聊天氛围。\n"
                        f"{summary_block}"
                        "请保持中性、自然判断，不要死盯某一段旧对话；如果上下文仍不明确，就自然地回一句“怎么了”“？”之类的话。"
                    )
            if conversation_fatigue_info and conversation_fatigue_info.get(
                "should_add_closing_hint", False
            ):
                fatigue_level = conversation_fatigue_info.get("fatigue_level", "none")
                consecutive_replies = conversation_fatigue_info.get(
                    "consecutive_replies", 0
                )

                if fatigue_level == "heavy":
                    fatigue_closing_prompt = (
                        f"\n\n[系统提示-对话收尾]\n"
                        f"你已与该用户连续对话 {consecutive_replies} 轮，请用符合你人格设定的方式自然收尾。\n"
                        f"禁止提及'疲劳'、'连续对话'、'系统提示'等元信息。\n"
                    )
                elif fatigue_level == "medium":
                    fatigue_closing_prompt = (
                        f"\n\n[系统提示-对话收尾]\n"
                        f"你与该用户已连续对话 {consecutive_replies} 轮，可以考虑用符合你人格设定的方式适当收尾。\n"
                        f"这只是建议，如果话题还有延续性可以继续。\n"
                        f"禁止提及'疲劳'、'连续对话'、'系统提示'等元信息。\n"
                    )

            # 🔧 v1.2.0: 缓存友好的提示词拼接顺序
            # 将静态内容（系统回复提示词、用户额外提示词）放在最前面，
            # 动态内容（对话上下文、发送者信息、疲劳提示）放在后面。
            # 这样AI服务商的前缀缓存（prefix caching）可以命中静态部分，降低调用成本。
            # 注意: 视频/文件路径已通过 enrich_media_markers 内联注入到 formatted_message

            # 🆕 v1.2.3.hotfix.2: 构建对话对象再确认 + 反元兜底（追加在 prompt 末尾，
            # 确保 AI 在读完所有历史/缓存/窗口缓冲消息后仍明确当前对话对象和输出要求）
            _sender_tail = ""
            if include_sender_info and sender_name:
                _sender_tail = (
                    f"\n\n当前对话对象：{sender_name}（ID:{sender_id}）。"
                )

            if prompt_mode == "override" and extra_prompt and extra_prompt.strip():
                # 覆盖模式：用户自定义提示词在前（静态），动态内容在后
                # 🔧 v1.2.2-hotfix.1: sender_emphasis 提前到 formatted_message 之前，
                # 让 AI 在阅读历史消息前就明确当前对话对象，避免被历史/窗口缓冲消息干扰
                full_prompt = (
                    extra_prompt.strip()
                    + sender_emphasis
                    + "\n\n"
                    + formatted_message
                    + (
                        "\n" + smart_batch_reply_hint_text
                        if smart_batch_reply_hint_text
                        else ""
                    )
                    + fatigue_closing_prompt
                    + pending_reply_hint
                    + single_at_message_reply_hint
                    + _sender_tail
                    + "\n\n---\n以上是消息上下文，请直接输出你的回复（不要无脑复读用户的消息，除非场景确实需要）"
                )
                if DEBUG_MODE:
                    logger.info(
                        "使用覆盖模式：用户自定义提示词完全替代默认系统提示词（缓存友好顺序）"
                    )
            else:
                # 拼接模式（默认）：静态系统指令已通过 PLUGIN_CUSTOM_STATIC_INSTRUCTIONS
                # 注入到 system_prompt（由 on_llm_request 追加），此处不再重复拼接。
                # prompt 仅保留动态内容，语义上属于"用户消息"的部分。
                full_prompt = (
                    "[请严格遵循 system prompt 中的指令进行回复]\n\n"
                    + sender_emphasis
                    + "\n"
                    + formatted_message
                    + (
                        "\n" + smart_batch_reply_hint_text
                        if smart_batch_reply_hint_text
                        else ""
                    )
                    + fatigue_closing_prompt
                    + pending_reply_hint
                    + single_at_message_reply_hint
                    + _sender_tail
                    + "\n\n---\n以上是消息上下文，请直接输出你的回复（不要无脑复读用户的消息，除非场景确实需要）"
                )

            logger.info(
                f"正在调用AI生成回复（当前发送者：{sender_name or '未知'}，ID:{sender_id}）..."
            )

            # 获取工具管理器并保存为 ToolSet（兼容新旧版本 AstrBot）
            # 说明：本函数主要用于普通回复链路；主动对话主流程实际在 proactive_chat_manager.py 中单独生成，
            # 那边已明确不注入工具提醒文本以避免浪费 token。这里保留工具兼容逻辑仅用于普通回复
            # 以及旧版 AstrBot 的 func_tool_manager 参数兼容，不会因为保留这段代码就强制触发工具调用。
            func_tools_mgr = context.get_llm_tool_manager()
            plugin_tool_set = None
            try:
                if hasattr(func_tools_mgr, "get_full_tool_set"):
                    plugin_tool_set = func_tools_mgr.get_full_tool_set()
                else:
                    plugin_tool_set = func_tools_mgr

                # 过滤未激活的工具（兼容 ToolSet.tools / FunctionToolManager.func_list）
                plugin_tools = getattr(plugin_tool_set, "tools", None)
                if plugin_tools is None:
                    plugin_tools = getattr(plugin_tool_set, "func_list", None)

                if plugin_tools is not None:
                    for tool in list(plugin_tools):
                        if hasattr(tool, "active") and not tool.active:
                            if hasattr(plugin_tool_set, "remove_tool"):
                                plugin_tool_set.remove_tool(tool.name)
                            elif hasattr(plugin_tool_set, "remove_func"):
                                plugin_tool_set.remove_func(tool.name)
            except Exception:
                pass

            # 🔧 修复：直接使用 persona_manager 获取最新人格配置，支持多会话和实时更新
            system_prompt = ""
            begin_dialogs_text = ""
            try:
                # 直接调用 get_default_persona_v3() 获取最新人格配置
                # 这样可以确保：1. 每次都获取最新配置 2. 支持不同会话使用不同人格
                default_persona = await context.persona_manager.get_default_persona_v3(
                    event.unified_msg_origin
                )

                system_prompt = default_persona.get("prompt", "")

                # 获取begin_dialogs并转换为文本（而不是放在contexts中）
                begin_dialogs = default_persona.get("_begin_dialogs_processed", [])
                if begin_dialogs:
                    # 将begin_dialogs转换为文本格式，并入prompt
                    dialog_parts = []
                    for dialog in begin_dialogs:
                        role = dialog.get("role", "user")
                        content = dialog.get("content", "")
                        if role == "user":
                            dialog_parts.append(f"用户: {content}")
                        elif role == "assistant":
                            dialog_parts.append(f"AI: {content}")
                    if dialog_parts:
                        begin_dialogs_text = (
                            "\n=== 预设对话 ===\n" + "\n".join(dialog_parts) + "\n\n"
                        )

                if DEBUG_MODE:
                    logger.info(
                        f"✅ 已获取当前人格配置（persona_manager），人格名: {default_persona.get('name', 'default')}, 长度: {len(system_prompt)} 字符"
                    )
                    if begin_dialogs_text:
                        logger.info(
                            f"已获取begin_dialogs并转换为文本，长度: {len(begin_dialogs_text)} 字符"
                        )
            except Exception as e:
                logger.warning(f"获取人格设定失败: {e}，使用空人格")

            # 如果有begin_dialogs，将其追加到prompt末尾（不破坏静态前缀缓存）
            # 🔧 v1.2.2-hotfix.1: 从 prompt 开头移到末尾，使 SYSTEM_REPLY_PROMPT（静态指令）
            # 保持在 prompt 最前面，提高前缀缓存命中概率
            if begin_dialogs_text:
                full_prompt += begin_dialogs_text

            # 🆕 v1.2.0: 改用 event.request_llm() 替代 provider.text_chat()
            # 这样可以让其他插件（如 emotionai）的 on_llm_request 钩子生效
            # 同时通过 event.set_extra() 传递标记，让 main.py 的钩子能识别并处理上下文冲突
            if image_urls:
                if DEBUG_MODE:
                    logger.info(f"🟢 [多模态AI] 传递 {len(image_urls)} 张图片给LLM")
                    if logger.level <= 10:  # DEBUG级别
                        for i, url in enumerate(image_urls):
                            logger.info(f"  图片 {i}: {url}")

            # 🆕 v1.2.0: 设置标记，让 main.py 的 on_llm_request 钩子能识别这是来自本插件的请求
            event.set_extra(PLUGIN_REQUEST_MARKER, True)
            # 存储插件自定义的上下文（用于替换平台 LTM 注入的上下文）
            event.set_extra(PLUGIN_CUSTOM_CONTEXTS, contexts)
            # 存储插件自定义的系统提示词
            event.set_extra(PLUGIN_CUSTOM_SYSTEM_PROMPT, system_prompt)
            # 存储插件自定义的完整 prompt（含历史上下文），供 on_llm_request 钩子恢复使用
            event.set_extra(PLUGIN_CUSTOM_PROMPT, full_prompt)
            # 🆕 v1.2.2-hotfix.1: 提取静态系统指令到独立 extra，由 on_llm_request 追加到 system_prompt
            # 注意: full_prompt 中保留原静态前缀以作安全网（钩子失败时仍可用）
            _reply_static_instructions = ReplyHandler.SYSTEM_REPLY_PROMPT
            if extra_prompt and extra_prompt.strip():
                _reply_static_instructions += (
                    f"\n\n用户补充说明:\n{extra_prompt.strip()}\n"
                )
            _reply_static_instructions += ReplyHandler.SYSTEM_REPLY_PROMPT_ENDING
            event.set_extra(
                PLUGIN_CUSTOM_STATIC_INSTRUCTIONS, _reply_static_instructions
            )
            if DEBUG_MODE:
                logger.info(
                    f"已设置静态指令 extra，长度: {len(_reply_static_instructions)} 字符"
                )
            # 存储图片 URL 列表
            event.set_extra(PLUGIN_IMAGE_URLS, image_urls)
            # 🆕 存储音频/语音 URL 列表（供 on_llm_request 钩子恢复）
            event.set_extra("_plugin_audio_urls", audio_urls)
            # 🔧 存储插件自身的工具集（ToolSet），用于在 on_llm_request 钩子中恢复
            # 新版 AstrBot 的 build_main_agent 会注入框架工具（shell/cron等），需要用插件的工具集替换
            event.set_extra(PLUGIN_FUNC_TOOL, plugin_tool_set)

            # 工具提醒只作为提醒层元信息传递，不影响实际工具调用
            event.set_extra(PLUGIN_ENABLE_TOOLS_REMINDER, enable_tools_reminder)
            event.set_extra(
                PLUGIN_TOOLS_REMINDER_PERSONA_FILTER,
                tools_reminder_persona_filter,
            )
            event.set_extra(PLUGIN_ALLOWED_TOOL_NAMES, allowed_tool_names)

            # 🔧 提取当前用户消息原文（不含历史上下文），作为向量检索类插件的召回查询词
            # 问题背景：本插件把完整群聊历史（可能 5000+ 字符）拼入 full_prompt 后传给
            #           event.request_llm(prompt=...)，而向量记忆插件（如 livingmemory）
            #           会在 on_llm_request 钩子中直接用 req.prompt 做向量检索。
            #           完整历史作为查询词会触发 embedding API token 超限警告并被截断。
            # 解决方案：event.request_llm() 的 prompt 参数只传当前用户消息的短文本。
            #           本插件的 on_llm_request 钩子（priority=-1，最后执行）会把
            #           req.prompt 换回完整 full_prompt，对 AI 的推理行为无任何影响。
            #           其他插件（livigmemory 等，priority=0）先执行，此时 req.prompt
            #           是短的当前消息，向量检索正常工作。
            current_message_for_retrieval = event.get_message_str() or ""
            # 🔧 修复：单独无信息@消息时 get_message_str() 返回 ""，部分平台/框架收到空 prompt 会
            # 跳过 LLM 调用，导致 on_llm_request 钩子不触发、AI 无回复。
            # 用占位符替代空字符串；on_llm_request 钩子(-1优先级)会把 req.prompt 换回
            # 完整的 full_prompt，此占位符不会被 AI 看到。
            prompt_for_request = current_message_for_retrieval or "[空消息]"
            event.set_extra(PLUGIN_CURRENT_MESSAGE, current_message_for_retrieval)

            if DEBUG_MODE:
                logger.info(
                    "🔧 [兼容模式] 已设置插件标记，将通过 event.request_llm() 调用 AI"
                )
                logger.info(f"  - contexts 数量: {len(contexts)}")
                logger.info(f"  - system_prompt 长度: {len(system_prompt)}")
                logger.info(f"  - full_prompt 长度: {len(full_prompt)}")
                logger.info(f"  - image_urls 数量: {len(image_urls)}")
                logger.info(f"  - audio_urls 数量: {len(audio_urls)}")
                logger.info(
                    f"  - 向量检索用短消息长度: {len(current_message_for_retrieval)}"
                )

            # 🆕 v1.2.0: 使用 event.request_llm() 发起请求
            # 这会触发平台的 on_llm_request 钩子，让其他插件能注入提示词
            # main.py 的 on_llm_request 钩子（priority=-1）会检测标记并把 req.prompt 换回完整 full_prompt
            # 🔧 兼容说明：func_tool_manager 在旧版 AstrBot (<=4.13) 中生效，
            # 在新版 (>=4.14) 中被静默忽略。保留此参数以确保旧版兼容。
            # 新版的工具注入问题由 on_llm_request 钩子中恢复 plugin_tool_set 来解决。
            return event.request_llm(
                prompt=prompt_for_request,
                func_tool_manager=func_tools_mgr,
                tool_set=plugin_tool_set,
                session_id=event.session_id,
                image_urls=image_urls,
                audio_urls=audio_urls,
                contexts=contexts,
                system_prompt=system_prompt,
            )

        except Exception as e:
            logger.error(f"{format_ai_error(e, '生成AI回复')}")
            # 返回错误消息
            return event.plain_result(
                f"生成回复时发生错误: {format_ai_error(e, '生成AI回复')}"
            )

    @staticmethod
    def check_if_already_replied(event: AstrMessageEvent) -> bool:
        """
        检查消息是否已被其他插件处理

        通过 _has_send_oper 标记判断，该标记在 event.send() 被调用后永久置为 True，
        不受框架 clear_result() 影响（框架在 handler 之间会清除 event.result，
        导致 get_result() 始终返回 None，因此不能依赖 get_result()）。

        Args:
            event: 消息事件

        Returns:
            True=已有回复，False=尚未回复
        """
        return getattr(event, "_has_send_oper", False)
