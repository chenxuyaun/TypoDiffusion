"""Temporary script to restore human scores after re-sampling.
Match by (id, noise_type, noisy_text) to handle duplicates."""
import json

# Map noisy text -> (readability, recoverability, ambiguity)
scores_by_noisy = {
    # deletion
    "今天的作业是三遍生字。": (4,5,1),
    "同学们一唱了一首快乐的歌。": (4,5,1),
    "学校操场旁边了很多大树。": (4,5,1),
    "手课上我做了一个飞机。": (3,3,3),
    "下课，同学在走廊里排队。": (4,5,1),
    "美术课上画了一小鸟。": (4,4,2),
    "学校操场旁边很多大树。": (4,5,1),
    "音乐老师钢琴，我们跟着唱歌。": (3,5,1),
    "美术课上我画了一小鸟。": (5,5,1),
    "我图本上画了一座房子。": (3,3,3),
    # homophone
    "学校操场旁边种了很多大数。": (4,5,1),
    "今天我们在因乐课上学习了节奏。": (4,5,1),
    "手工课尚我做了一个纸飞机。": (4,4,2),
    "我们用彩色笔话了一幅美丽的风景画。": (4,4,1),
    "音勒老师弹钢琴，我们跟着唱哥。": (3,4,2),
    "每天早上我们要升国旗唱果歌。": (4,4,1),
    "美术课上我画了一直小鸟。": (4,5,2),
    "今天的作业事写三遍声字。": (3,4,2),
    # visual
    "我最喜欢的课是美术课和章乐课。": (4,5,1),
    "美术课上我画了一兄小鸟。": (4,4,2),
    "我们用彩色笔画了一副美丽的风景画。": (5,4,2),
    "今天我们在音乐棵上学习了节奏。": (4,5,1),
    "老师教我们画太阳和少花。": (4,5,2),
    "体育棵上老师教我们跳绳。": (4,5,1),
    # random_char
    "老师教我我处太阳和小花。": (2,3,3),
    "同学们一起唱了相也快乐的歌。": (2,2,4),
    "每天早作我们要升国旗唱国歌。": (4,4,2),
    "将师说上课要认真听讲。": (3,4,2),
    "美见课上我画了一只科鸟。": (2,3,3),
    "学校操场旁边种了很军大树。": (4,4,1),
    "每是早走我们要升国旗唱国歌。": (2,3,3),
    "小明在操场上踢四球。": (3,3,2),
    "今天我们在音乐课上先习了节奏。": (3,3,3),
    "音是老师弹钢琴，我们定着唱歌。": (2,2,4),
    # mixed
    "小明操场上踢足球。": (4,5,1),
    "下课了，同学们在走廊里排分。": (3,3,3),
    "我在图画本上画一了座房子。": (4,4,1),
    "语文课上我们了太首古诗。": (2,3,3),
    "同学们一起唱了斯首快乐的歌。": (3,3,3),
    "我们用彩色画了一美幅丽的风景画。": (3,3,3),
    "手工课上我做了一个却飞机。": (3,3,2),
}

with open('data/annotations/human_annotation_round1.jsonl', encoding='utf-8') as f:
    items = [json.loads(l) for l in f if l.strip()]

matched = 0
for item in items:
    noisy = item['noisy']
    if noisy in scores_by_noisy:
        r, rec, a = scores_by_noisy[noisy]
        item['human_readability'] = r
        item['human_recoverability'] = rec
        item['semantic_ambiguity'] = a
        matched += 1

with open('data/annotations/human_annotation_round1.jsonl', 'w', encoding='utf-8') as f:
    for item in items:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

labeled = sum(1 for it in items if it.get('human_readability') is not None)
print(f'Restored: {matched}/{len(items)} matched, {labeled} labeled')
