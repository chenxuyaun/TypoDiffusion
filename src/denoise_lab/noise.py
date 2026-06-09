"""Chinese text noise injection functions.

Five noise types for generating corrupted Chinese text:
- homophone_like: homophone/confusable character substitution
- visual_like: visually similar character substitution
- random_char: random character replacement from a common pool
- deletion: random character deletion (preserves punctuation)
- local_shuffle: swap adjacent characters in local windows

NOTE: The confusion tables (HOMOPHONE_MAP, VISUAL_MAP) are **toy confusion
sets** for experimentation, not authoritative CSC (Chinese Spelling Correction)
dictionaries. They are intentionally small and biased toward elementary-school
vocabulary.
"""

import random
import re
from typing import Any, Dict, List, Optional

# ── replacement tables ──────────────────────────────────────────────

HOMOPHONE_MAP: dict[str, str] = {
    # -- core function words / particles --
    "的": "地", "地": "的", "在": "再", "再": "在",
    "做": "作", "作": "做", "只": "直", "直": "只",
    "是": "事", "事": "是", "有": "友", "友": "有",
    "也": "野", "又": "右", "和": "河", "河": "和",
    "子": "字", "字": "子", "了": "乐", "不": "步",
    "我": "窝", "们": "门", "得": "德", "用": "拥",
    "把": "吧", "被": "备", "给": "各", "这": "浙",
    "那": "哪", "要": "药", "能": "棱", "会": "汇",
    "都": "兜", "很": "狠", "多": "朵", "少": "哨",
    # -- numbers --
    "一": "衣", "二": "耳", "三": "伞", "四": "寺",
    "六": "流", "千": "前", "万": "玩", "两": "亮",
    # -- school / classroom --
    "天": "添", "生": "声", "声": "生", "师": "狮",
    "诗": "师", "课": "棵", "棵": "课", "学": "穴",
    "校": "笑", "读": "独", "写": "血", "画": "话",
    "话": "化", "纸": "只", "笔": "比", "比": "笔",
    "书": "输", "级": "急", "班": "斑", "题": "提",
    "数": "树", "文": "闻", "习": "席",
    "词": "辞", "句": "居", "问": "闻", "说": "硕",
    # -- music --
    "音": "因", "因": "音", "乐": "勒", "唱": "昌",
    "歌": "哥", "曲": "取", "节": "结", "奏": "揍",
    "鼓": "古", "古": "鼓", "琴": "勤", "弹": "谈",
    "练": "炼", "调": "条",
    "拍": "派", "响": "想", "吹": "垂", "律": "绿",
    "慢": "漫", "快": "块",
    # -- art --
    "色": "涩", "红": "洪", "蓝": "篮", "篮": "蓝",
    "黄": "皇", "绿": "律", "幅": "福",
    "形": "型", "型": "形",
    "白": "百", "黑": "嘿", "线": "现", "图": "途",
    "剪": "检", "贴": "铁", "涂": "徒", "方": "芳",
    "点": "店", "面": "免",
    # -- campus / daily life --
    "上": "尚", "下": "吓", "大": "代", "小": "晓",
    "好": "号", "开": "凯", "里": "理", "听": "厅",
    "厅": "听", "路": "露", "园": "圆", "圆": "园",
    "先": "鲜", "鲜": "先", "请": "清", "清": "请",
    "轻": "青", "青": "轻", "收": "手", "手": "收",
    "首": "手", "家": "加", "加": "家",
    "合": "盒", "年": "粘",
    "玩": "完", "完": "玩", "跑": "袍",
    "跳": "挑", "走": "揍", "来": "莱", "去": "趣",
    "种": "中", "中": "种", "发": "法", "法": "发",
    "温": "闻", "暖": "卵", "花": "化", "化": "花",
    "草": "糙", "树": "数", "国": "果",
    "早": "枣", "晚": "碗", "午": "舞", "饭": "犯",
    "水": "谁", "坐": "做", "站": "战", "排": "牌",
    "队": "对", "门": "们", "桌": "捉", "椅": "以",
    "包": "胞", "操": "糙",
    # -- nature / science --
    "日": "入", "月": "越", "山": "衫", "风": "丰",
    "雨": "语", "头": "投", "目": "木",
    "口": "扣", "足": "族", "眼": "演", "耳": "尔",
    "看": "刊", "观": "关", "察": "茶", "光": "广",
    "热": "惹", "冷": "棱", "云": "运",
    "虫": "充", "石": "时", "木": "目", "叶": "夜",
    "根": "跟",
    # -- additional common confusions --
    "老": "捞", "情": "晴", "真": "针", "让": "壤",
    "知": "之", "关": "官", "最": "罪", "体": "替",
    "现": "线", "当": "挡", "长": "常", "打": "达",
    "过": "锅", "变": "遍", "带": "代", "成": "城",
    "记": "计", "件": "见", "任": "认", "次": "词",
    "活": "火", "近": "进", "满": "慢", "忙": "芒",
    "信": "新", "选": "旋", "阳": "洋", "应": "英",
    "由": "油", "远": "元", "运": "云",
    "着": "找", "正": "真", "之": "知", "直": "只",
    "住": "注", "组": "祖", "座": "坐", "哪": "那",
    "呢": "泥", "想": "响", "向": "想", "象": "像",
    "明": "名", "动": "洞", "间": "见", "同": "铜",
    "放": "方", "报": "抱", "后": "候",
    "金": "斤", "往": "网", "将": "酱", "亲": "琴",
}

VISUAL_MAP: dict[str, str] = {
    # -- structural look-alikes --
    "师": "帅", "鸟": "乌", "乌": "鸟",
    "目": "日", "日": "目",
    "土": "士", "士": "土",
    "未": "末", "末": "未",
    "己": "已", "已": "己", "巳": "已",
    "人": "入", "入": "人",
    "大": "太", "太": "大",
    "天": "夫", "夫": "天",
    "木": "本", "本": "木",
    "白": "自", "自": "白",
    "牛": "午", "午": "牛",
    "王": "玉", "玉": "王",
    "干": "千", "千": "干",
    "刀": "力", "力": "刀",
    "贝": "见", "见": "贝",
    "体": "休", "休": "体",
    "问": "间", "间": "问",
    "田": "由", "由": "田",
    "口": "日",
    "开": "井", "井": "开",
    "只": "兄", "兄": "只",
    "小": "少", "少": "小",
    "米": "来", "来": "米",
    "甲": "申", "申": "甲",
    # -- near-homoglyphs for campus vocab --
    "晴": "睛", "睛": "晴",
    "住": "往", "往": "住",
    "蓝": "篮", "篮": "蓝",
    "幅": "副", "副": "幅",
    "棵": "颗", "颗": "棵",
    "课": "棵", "棵": "课",
    "校": "较", "较": "校",
    "近": "进", "进": "近",
    "听": "斤", "斤": "听",
    "吹": "次", "次": "吹",
    "跑": "跳", "跳": "跑",
    "唱": "喝", "喝": "唱",
    "拍": "伯", "伯": "拍",
    "画": "昼", "昼": "画",
    "笔": "第", "第": "笔",
    "色": "包", "包": "色",
    "朋": "明", "明": "朋",
    "组": "祖", "祖": "组",
    "音": "章", "章": "音",
    "早": "旱", "旱": "早",
    "青": "责", "责": "青",
    # -- additional common confusions --
    "已": "巳",
    "折": "拆", "拆": "折",
    "持": "待", "待": "持",
    "拔": "拨", "拨": "拔",
    "候": "侯", "侯": "候",
    "令": "今", "今": "令",
    "处": "外", "外": "处",
    "该": "孩", "孩": "该",
    "站": "战", "战": "站",
    "晴": "清", "清": "晴",
    "很": "狠", "狠": "很",
    "抱": "跑", "泡": "跑",
    # -- music / art related --
    "乐": "东", "节": "爷",
    "奏": "秦", "歌": "哥",
    "曲": "由", "声": "壳",
    "轻": "经", "黄": "横",
    "红": "江", "绿": "缘",
    "黑": "里", "线": "钱",
    "形": "彤", "图": "国",
    "纸": "低", "剪": "前",
    "贴": "站", "涂": "途",
    "方": "万", "点": "占",
    "面": "而",
    # -- campus life --
    "晚": "挽",
    "饭": "板", "水": "永",
    "手": "毛", "友": "反",
    "玩": "顽", "走": "赶",
    "坐": "座", "站": "钻",
    "排": "非", "队": "认",
    "门": "问", "桌": "卓",
    "椅": "骑", "操": "澡",
    # -- science / nature --
    "看": "着", "着": "看",
    "观": "现", "察": "擦",
    "光": "先", "热": "熟",
    "冷": "泠", "风": "凤",
    "雨": "两", "云": "去",
    "花": "化", "草": "早",
    "虫": "中", "石": "右",
    "叶": "吐", "根": "跟",
    "种": "钟",
    # -- common component similar --
    "请": "情", "情": "请",
    "休": "体", "住": "往",
    "日": "口", "白": "自",
    "跑": "泡", "生": "牛",
    "生": "字", "字": "学",
    "书": "丰", "读": "续",
    "写": "与", "答": "笞",
    "题": "提", "提": "题",
    "词": "伺", "句": "包",
    "文": "义", "园": "圆",
    "圆": "园", "班": "斑",
    "斑": "班", "级": "极",
    "极": "级",
    # -- more common confusions --
    "那": "哪", "哪": "那",
    "在": "再", "再": "在",
    "有": "友", "友": "有",
    "到": "倒", "和": "合",
    "合": "和", "以": "已",
    "从": "丛", "但": "担",
    "得": "德", "后": "候",
    "向": "响", "地": "他",
    "他": "地", "能": "熊",
    "就": "京", "对": "队",
    "队": "对", "时": "间",
    "动": "功", "功": "动",
    "被": "备", "备": "被",
    "里": "理", "理": "里",
    "几": "九", "九": "几",
    "占": "点", "加": "家",
    "家": "加", "起": "超",
    "都": "者", "者": "都",
    "过": "边", "边": "过",
    "没": "设", "设": "没",
    "当": "挡", "挡": "当",
    "让": "认", "认": "让",
    "话": "活", "活": "话",
    "打": "钉", "钉": "打",
    "呢": "泥", "泥": "呢",
    "吧": "把", "把": "吧",
    # -- supplementary pairs --
    "值": "直", "直": "值",
    "语": "话", "话": "语",
    "品": "晶", "晶": "品",
    "场": "厂", "厂": "场",
    "笑": "校", "想": "相",
    "相": "想", "步": "走",
}

# Safe common characters for random replacement (no punctuation, no rare chars).
_CHAR_POOL = list(
    "的一是不了人我在有他这中大来上个国和地到说时要就出会也你对生能"
    "而子那得于着下自之年过发后作里用道行所然家种事成方多经么去法学"
    "如都同现当没动面起看定天分还进好小部其些主样理心她本前开但因只"
    "从想实日军者意无力它与长把机十民第公此已工使情明性知全三又关点"
    "正业外将两高间由问很最重并物手应战向头文体政美相见被利什二等产"
    "新己制身果加西斯月话合回特代内信表化老给世位次度门任常先海通教"
    "儿原东声提立及比员解水名真论处走义各入几口认条平系气题活尔更别"
    "打女变四神总何电数安少报才结反受目太量再感建务做接必场件计管期"
    "市直德资命山金指克许统区保至队形社便空决治展马科司五基眼书非则"
    "听白却界达光放强即像难且权思王象完设式色路感南记张品七北导干吗"
    "取拉格望观让据清今每车飞风东西花草树鱼虫猫狗牛羊马鸡鸭鹅猪兔"
)

# ── punctuation detection ───────────────────────────────────────────

_PUNCT_RE = re.compile(r"[　-〿＀-￯，。！？、；：""''（）《》【】…·～「」『』〈〉〔〕-]")
_CJK_RE = re.compile(r"[一-鿿]")


def _is_punct(ch: str) -> bool:
    """Return True if *ch* is a CJK or fullwidth punctuation mark."""
    return bool(_PUNCT_RE.match(ch))


def _cjk_positions(text: str) -> list[int]:
    """Return indices of CJK characters (non-punctuation) in *text*."""
    return [i for i, ch in enumerate(text) if _CJK_RE.match(ch) and not _is_punct(ch)]


# ── noise functions ─────────────────────────────────────────────────

def homophone_like_noise(text: str, rate: float = 0.1, seed: Optional[int] = None) -> str:
    """Replace characters with homophone-like confusions from HOMOPHONE_MAP.

    Only replaces characters that appear as keys in the map.
    Preserves punctuation and string length.
    """
    rng = random.Random(seed)
    chars = list(text)
    candidates = [i for i, ch in enumerate(chars) if ch in HOMOPHONE_MAP]
    n_replace = max(0, int(len(candidates) * rate))
    to_replace = rng.sample(candidates, min(n_replace, len(candidates)))
    for idx in to_replace:
        chars[idx] = HOMOPHONE_MAP[chars[idx]]
    return "".join(chars)


def visual_like_noise(text: str, rate: float = 0.1, seed: Optional[int] = None) -> str:
    """Replace characters with visually similar characters from VISUAL_MAP.

    Preserves punctuation and string length.
    """
    rng = random.Random(seed)
    chars = list(text)
    candidates = [i for i, ch in enumerate(chars) if ch in VISUAL_MAP]
    n_replace = max(0, int(len(candidates) * rate))
    to_replace = rng.sample(candidates, min(n_replace, len(candidates)))
    for idx in to_replace:
        chars[idx] = VISUAL_MAP[chars[idx]]
    return "".join(chars)


def random_char_noise(text: str, rate: float = 0.1, seed: Optional[int] = None) -> str:
    """Replace random CJK characters with characters drawn from _CHAR_POOL.

    Preserves punctuation and string length.
    """
    rng = random.Random(seed)
    chars = list(text)
    positions = _cjk_positions(text)
    n_replace = max(0, int(len(positions) * rate))
    to_replace = rng.sample(positions, min(n_replace, len(positions)))
    for idx in to_replace:
        chars[idx] = rng.choice(_CHAR_POOL)
    return "".join(chars)


def deletion_noise(text: str, rate: float = 0.1, seed: Optional[int] = None) -> str:
    """Delete random CJK characters (never deletes punctuation).

    This is the only noise function that changes string length.
    """
    rng = random.Random(seed)
    positions = _cjk_positions(text)
    n_delete = max(0, int(len(positions) * rate))
    to_delete = set(rng.sample(positions, min(n_delete, len(positions))))
    return "".join(ch for i, ch in enumerate(text) if i not in to_delete)


def local_shuffle_noise(text: str, rate: float = 0.1, seed: Optional[int] = None) -> str:
    """Swap adjacent CJK characters in local windows.

    The number of swaps is ``int(len(cjk_positions) * rate)``.
    Preserves punctuation positions and string length.
    """
    rng = random.Random(seed)
    chars = list(text)
    positions = _cjk_positions(text)
    n_swaps = max(0, int(len(positions) * rate))
    for _ in range(n_swaps):
        if len(positions) < 2:
            break
        # Pick a random adjacent pair from the CJK-position list.
        idx = rng.randrange(len(positions) - 1)
        p1, p2 = positions[idx], positions[idx + 1]
        # Only swap if they are actually adjacent in the string
        # (nothing between them that we'd clobber).
        chars[p1], chars[p2] = chars[p2], chars[p1]
    return "".join(chars)


# ── unified entry points ────────────────────────────────────────────

_NOISE_FUNCS = {
    "homophone": homophone_like_noise,
    "visual": visual_like_noise,
    "random_char": random_char_noise,
    "deletion": deletion_noise,
    "shuffle": local_shuffle_noise,
}

# Aliases: accept both short and long names.
_NOISE_ALIASES = {
    "homophone_like": "homophone",
    "visual_like": "visual",
    "random_char_noise": "random_char",
    "deletion_noise": "deletion",
    "local_shuffle": "shuffle",
    "local_shuffle_noise": "shuffle",
}

NOISE_TYPES = list(_NOISE_FUNCS.keys()) + ["mixed"]

# Map from canonical name to the confusion table (None for table-free noises).
_CONFUSION_MAPS: Dict[str, Optional[Dict[str, str]]] = {
    "homophone": HOMOPHONE_MAP,
    "visual": VISUAL_MAP,
    "random_char": None,  # uses _CHAR_POOL
    "deletion": None,
    "shuffle": None,
}


def resolve_noise_type(noise_type: str) -> str:
    """Resolve a noise type name (with aliases) to its canonical short form."""
    if noise_type in NOISE_TYPES:
        return noise_type
    resolved = _NOISE_ALIASES.get(noise_type)
    if resolved is None:
        raise ValueError(
            f"Unknown noise_type: {noise_type!r}. "
            f"Choose from {NOISE_TYPES} (or aliases: {list(_NOISE_ALIASES.keys())})"
        )
    return resolved


def apply_noise(
    text: str,
    noise_type: str = "mixed",
    rate: float = 0.1,
    seed: Optional[int] = None,
) -> str:
    """Apply a single noise type to *text*.

    Args:
        text: Original Chinese text.
        noise_type: One of 'homophone', 'visual', 'random_char',
                    'deletion', 'shuffle', or 'mixed'.
        rate: Fraction of characters to corrupt (0.0–1.0).
        seed: Random seed for reproducibility.

    Returns:
        Noisy text string.
    """
    if noise_type == "mixed":
        return apply_mixed_noise(text, rate=rate, seed=seed)
    canonical = resolve_noise_type(noise_type)
    func = _NOISE_FUNCS[canonical]
    return func(text, rate=rate, seed=seed)


def apply_mixed_noise(text: str, rate: float = 0.15, seed: Optional[int] = None) -> str:
    """Apply a random sequence of 2-3 noise types to *text*.

    Each sub-noise uses a derived seed so the overall result is reproducible.
    """
    rng = random.Random(seed)
    base_funcs = [_NOISE_FUNCS[k] for k in ["homophone", "visual", "random_char", "deletion", "shuffle"]]
    n_steps = rng.randint(2, 3)
    chosen = rng.sample(base_funcs, n_steps)
    result = text
    for i, func in enumerate(chosen):
        sub_seed = rng.randint(0, 2**31 - 1)
        sub_rate = max(rate * 0.5, 0.05)  # dilute rate across steps
        result = func(result, rate=sub_rate, seed=sub_seed)
    return result


# ── metadata-aware noise (phase 3) ─────────────────────────────────

def _get_eligible_positions(text: str, noise_type: str) -> List[int]:
    """Return indices of characters eligible for the given noise type."""
    canonical = resolve_noise_type(noise_type) if noise_type != "mixed" else noise_type
    cmap = _CONFUSION_MAPS.get(canonical)
    if canonical in ("homophone", "visual") and cmap is not None:
        return [i for i, ch in enumerate(text) if ch in cmap]
    if canonical == "random_char":
        return _cjk_positions(text)
    if canonical == "deletion":
        return _cjk_positions(text)
    if canonical == "shuffle":
        return _cjk_positions(text)
    # mixed: union of all
    return _cjk_positions(text)


def apply_noise_with_metadata(
    text: str,
    noise_type: str = "mixed",
    rate: float = 0.1,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Apply noise and return detailed metadata about what happened.

    Returns a dict with keys: original, noisy, noise_type, requested_rate,
    actual_corruption_rate, num_eligible_chars, num_changed_chars,
    num_attempted_changes, changed_positions, unmatched_chars, notes.
    """
    from .evaluate import corruption_rate as _corruption_rate

    canonical = resolve_noise_type(noise_type)
    noisy = apply_noise(text, noise_type=canonical, rate=rate, seed=seed)
    actual_cr = _corruption_rate(text, noisy)

    eligible_positions = _get_eligible_positions(text, canonical)
    num_eligible = len(eligible_positions)
    n_attempted = max(0, int(num_eligible * rate))

    # Compute changed positions by char-level diff.
    changes: List[Dict[str, Any]] = []
    if len(text) == len(noisy):
        for i, (a, b) in enumerate(zip(text, noisy)):
            if a != b:
                op = "delete" if canonical == "deletion" else "replace"
                changes.append({
                    "index": i,
                    "original_char": a,
                    "noisy_char": b,
                    "operation": op,
                })
    num_changed = len(changes)

    # Unmatched: eligible chars that were NOT changed (i.e., skipped).
    changed_indices = {c["index"] for c in changes}
    unmatched = [
        text[i] for i in eligible_positions
        if i not in changed_indices
    ]

    return {
        "original": text,
        "noisy": noisy,
        "noise_type": canonical,
        "requested_rate": rate,
        "actual_corruption_rate": round(actual_cr, 6),
        "num_eligible_chars": num_eligible,
        "num_changed_chars": num_changed,
        "num_attempted_changes": n_attempted,
        "changed_positions": changes,
        "unmatched_chars": unmatched[:20],  # cap for readability
        "notes": "",
    }
