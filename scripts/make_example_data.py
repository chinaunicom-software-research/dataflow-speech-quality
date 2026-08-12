"""Generate the synthetic example dataset shipped with this extension.

All values are fabricated: no real customer data, phone numbers or ID numbers.
The raw text deliberately contains filler words, homophone errors and fake
sensitive values so the cleaning operator has something to actually do.
"""

import json
import os

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "dataflow_speech_quality",
    "data",
)


def _metadata(order_id, call_id, score, duration, complete=1, level=4):
    return {
        "ORDER_INFO": {
            "ORDER_ID": order_id,
            "PROVINCE_CODE": "310000",
            "NET_TYPE_CODE": "5G",
            "SCENE_TYPE": "套餐推荐",
            "ORDER_KIND": "外呼营销",
            "CANCEL_TAG": "0",
        },
        "VISIT_RECORD_INFO": {
            "CALL_ID": call_id,
            "VISIT_USED_TIME": duration,
            "IVR_URL": f"https://example.invalid/recordings/{call_id}.wav",
        },
        "CUSTOMER_PROFILE": "中年男性，长期使用5G套餐，月均消费80元",
        "VISIT_CHECK_INFO": {
            "RULE_CHECK_SCORE": score,
            "HUMAN_CHECK_RESULT": {
                "CALL_COMPLATE_EVALUATE": complete,
                "LEVEL_EVALUATE": level,
                "SKILL_EVALUATE": {
                    "OPENING_EVALUATION": 4,
                    "NEED_MINING_ABILITY": 4,
                    "OBJECTION_HANDLING_ABILITY": 3,
                    "CLARITY_OF_EXPRESSION": 0,
                    "EMOTION_AND_ATTITUDE": 1,
                },
            },
        },
    }


def _turn(speaker_id, start, end, content):
    return {"speakerId": speaker_id, "startTime": start, "endTime": end, "content": content}


ROWS = [
    {
        "call_id": "CALL20260301001",
        "metadata": _metadata("ORD250301A0001", "CALL20260301001", 88, 132),
        "transcript": [
            _turn(1, 0.0, 4.2, "嗯，您好，这边是客服中心，请问是[联系人]先生吗？"),
            _turn(2, 4.5, 6.8, "啊对对，是我是我，你说。"),
            _turn(1, 7.0, 15.4, "那个，我们看到您这边的4G套参用了挺久了，想给您推荐一个5G的留量包。"),
            _turn(2, 15.6, 22.0, "呃，多少钱一个月啊？我现在这个是五十块。"),
            _turn(1, 22.3, 31.5, "新的套餐是三块五一天，算下来一个月大概一百零五块，流量翻倍。"),
            _turn(2, 31.8, 38.0, "有点贵啊，那个，能不能便宜点？我手机号是13800138000。"),
            _turn(1, 38.2, 47.6, "我帮您申请一个优惠，下个礼拜一之前办理可以打八折。"),
            _turn(2, 47.9, 50.2, "哦哦，那行吧，你帮我办。"),
            _turn(1, 50.5, 56.0, "好的，已经为您办理成功，明天下午三点半生效。"),
            _turn(2, 56.2, 57.4, "嗯嗯，好，谢谢。"),
        ],
    },
    {
        "call_id": "CALL20260301002",
        "metadata": _metadata("ORD250301A0002", "CALL20260301002", 45, 96, complete=0, level=2),
        "transcript": [
            _turn(1, 0.0, 3.5, "您好，请问是办理宽带业务的用户吗？"),
            _turn(2, 3.7, 5.0, "不需要不需要。"),
            _turn(1, 5.2, 9.8, "那个，我们这边有优惠活动，能耽误您一分钟吗？"),
            _turn(2, 10.0, 11.2, "。。。"),
            _turn(2, 11.5, 13.0, "不用了，谢谢。"),
        ],
    },
    {
        "call_id": "CALL20260301003",
        "metadata": _metadata("ORD250301A0003", "CALL20260301003", 76, 210),
        "transcript": [
            _turn(1, 0.0, 5.1, "您好，这边是话费充植业务的查寻专线。"),
            _turn(2, 5.3, 12.4, "嗯，我想问一下我上个月的话费怎么扣了两千二啊？"),
            _turn(1, 12.6, 24.0, "我帮您查一下，[noise] 您上月有一笔国际漫游费用，三万五千元的额度里扣除的。"),
            _turn(2, 24.2, 30.5, "啊？我我我没出国啊，这个肯定有问题。"),
            _turn(1, 30.8, 42.0, "您别着急，我这边帮您提交工单核查，我的密码是生日那个提示您别告诉别人。"),
            _turn(2, 42.3, 46.0, "那要多久能处理好？"),
            _turn(1, 46.2, 55.8, "预计三个工作日，处理结果会短信通知您，地址是上海市浦东新区某某路123号。"),
            _turn(2, 56.0, 58.2, "行，那我等消息。"),
        ],
    },
]


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    out_path = os.path.join(DATA_DIR, "example_calls.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for row in ROWS:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(ROWS)} example calls to {out_path}")


if __name__ == "__main__":
    main()
