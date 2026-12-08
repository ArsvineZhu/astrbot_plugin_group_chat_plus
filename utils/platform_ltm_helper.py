"""Read image captions from AstrBot's group context for the same event."""

import asyncio
import time
from typing import Optional, Tuple

from astrbot.api.event import AstrMessageEvent

from .reply_chain_utils import analyze_chain, has_image_in_chain


class PlatformLTMHelper:
    @staticmethod
    def _group_context(context):
        for metadata in context.get_all_stars():
            instance = metadata.star_cls
            group_context = getattr(instance, "group_chat_context", None)
            if group_context is not None:
                return group_context
        return None

    @staticmethod
    def _caption_for_event(group_context, event: AstrMessageEvent) -> Optional[str]:
        record_id = event.get_extra("_group_context_record_id")
        if not record_id:
            return None
        origin = event.unified_msg_origin
        ids = group_context._record_ids.get(origin, ())
        records = group_context.raw_records.get(origin, ())
        for current_id, record in zip(ids, records):
            if current_id != record_id:
                continue
            _, separator, content = record.partition("]: ")
            if separator and "[Image:" in content:
                return content.replace("[Image:", "[图片内容:").strip()
            return None
        return None

    @staticmethod
    async def extract_image_caption_from_platform(
        context,
        event: AstrMessageEvent,
        max_wait: float = 2.0,
        retry_interval: int = 50,
        fast_check_count: int = 5,
    ) -> Tuple[bool, Optional[str]]:
        group_context = PlatformLTMHelper._group_context(context)
        if group_context is None or not group_context.cfg(event).get("image_caption"):
            return False, None

        deadline = time.monotonic() + max(0, max_wait)
        attempts = 0
        while True:
            result = PlatformLTMHelper._caption_for_event(group_context, event)
            if result:
                return True, result
            # Once an event has a record ID, the platform has finished processing it.
            if event.get_extra("_group_context_record_id") or time.monotonic() >= deadline:
                return False, None
            delay = 0.02 if attempts < fast_check_count else max(0.01, retry_interval / 1000)
            await asyncio.sleep(min(delay, max(0, deadline - time.monotonic())))
            attempts += 1

    @staticmethod
    def has_image_in_message(event: AstrMessageEvent) -> bool:
        return has_image_in_chain(event.message_obj.message)

    @staticmethod
    def is_pure_image_message(event: AstrMessageEvent) -> bool:
        has_image, has_text, _ = analyze_chain(event.message_obj.message)
        return has_image and not has_text
