"""
SFT (chat fine-tuning) data: download, convert to one chat format, tokenize.

  .\.venv\Scripts\python.exe prepare/prepare_sft.py download     # ~4.3GB into data/raw/sft
  .\.venv\Scripts\python.exe prepare/prepare_sft.py build        # -> data/sft/{train,val}_*.bin + meta.json

Sources (counts are the default caps, see MIX):
  smol-koreantalk   Korean translation of smol-smoltalk (SmolLM2's chat data, made for small models)
  smol-smoltalk     the English original (rows are sampled independently, so some appear in both languages)
  KoAlpaca v1.1a    real Korean questions (Naver KnowledgeiN) with written answers
  everyday-conv.    short English small talk
  KorQuAD / SQuAD   "read this document and answer" (grounded answers for RAG); 20% get a document from
                    another article and the answer "the document does not say", to teach not making things up
  AI Hub 일반상식   Korean Wikipedia reading QA (data/raw/aihub/일반상식, downloaded by hand from aihub.or.kr)
  AI Hub 감성대화   natively Korean multi-turn conversations: a person talks about a worry, the other side
                    answers with empathy (data/raw/aihub/감성대화, by hand). Natural spoken Korean, to
                    soften the translated tone of smol-koreantalk
  GSM8K (en, ko)    grade-school word problems; their <<12*2=24>> annotations become calculator tool calls
  orca-math (ko)    Korean word problems with worked solutions
  MetaMathQA        English step-by-step math solutions (smoltalk's 50k subset; GSM8K/MATH level)
  self-oss-instruct Python coding exercises with explanations (smoltalk subset)
  arithmetic        synthetic "347 + 589?" questions answered with the calculator tool
  identity          who the model is (IDENTITY below)
  systemchats       personas and style rules in the system prompt (smoltalk systemchats-30k, English)
  lang_switch       "always answer in English/Korean" in the system prompt (from smol-koreantalk's parallel text)
  persona           a name and role given in the system prompt, used when asked who it is
  (+ 8% of ordinary chats get a plain system prompt such as "You are a helpful assistant.")
"""
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)  # the gpt package lives in the project root
_os.chdir(_ROOT)  # data/, ckpt/, tokenizer/ are relative to the project root
import argparse
import collections
import glob
import json
import os
import random
import re

import numpy as np
import pyarrow.parquet as pq

from gpt.chat import ChatFormat, calc
from gpt.tokenizer import load_tokenizer

RAW = "data/raw/sft"
OUT = "data/sft"
SEQ = 4096  # context length of the model being fine-tuned (--seq); conversations longer than this are cut

DOWNLOADS = [
    ("lemon-mint/smol-koreantalk", [f"data/train-0000{i}-of-00008.parquet" for i in range(8)]),
    ("HuggingFaceTB/smol-smoltalk", [f"data/train-0000{i}-of-00004.parquet" for i in range(4)]),
    ("beomi/KoAlpaca-v1.1a", ["data/train-00000-of-00001-21df739eb88d711e.parquet"]),
    ("HuggingFaceTB/everyday-conversations-llama3.1-2k", ["data/train_sft-00000-of-00001.parquet"]),
    ("KorQuAD/squad_kor_v1", ["squad_kor_v1/train-00000-of-00001.parquet"]),
    ("rajpurkar/squad", ["plain_text/train-00000-of-00001.parquet"]),
    ("openai/gsm8k", ["main/train-00000-of-00001.parquet"]),
    ("kuotient/orca-math-word-problems-193k-korean", ["data/train-00000-of-00001.parquet"]),
    ("kuotient/gsm8k-ko", ["data/train-00000-of-00001.parquet"]),
    ("HuggingFaceTB/smoltalk", ["data/metamathqa-50k/train-00000-of-00001.parquet",
                                "data/self-oss-instruct/train-00000-of-00001.parquet",
                                "data/systemchats-30k/train-00000-of-00001.parquet"]),
]
AIHUB_QA = "data/raw/aihub/일반상식/02_squad_질문_답변_제시문_말뭉치.zip"  # optional, downloaded by hand
AIHUB_EMO = "data/raw/aihub/*감성대화*"  # optional: folder(s) with the 감성 대화 말뭉치 zips or json, any layout

# Max conversations per source (None = all).
MIX = {
    "ko_talk": 160_000,
    "en_talk": 110_000,
    "koalpaca": None,
    "everyday": None,
    "korquad": 30_000,
    "squad": 20_000,
    "aihub_qa": 40_000,
    "aihub_emo": 40_000,
    "gsm8k": None,
    "gsm8k_ko": None,
    "ko_math": 50_000,
    "en_math": 30_000,
    "code": 25_000,
    "arith": 12_000,
    "identity": None,
    "systemchats": 20_000,
    "lang_switch": 8_000,
    "persona": 3_000,
}

IDENTITY = {
    "ko_name": "",   # e.g. "하늘"; empty = the model has no name
    "en_name": "",
}

# Replies that claim to be another company's model would teach the wrong identity.
OTHER_MODEL = re.compile(r"ChatGPT|OpenAI|GPT-[34]|Claude|Anthropic|SmolLM|Hugging ?Face|Google의 |Gemini|Llama|"
                         r"Meta AI|Qwen|Alibaba|오픈AI|챗GPT", re.I)


def rows(repo_dir, pattern="**/*.parquet"):
    for f in sorted(glob.glob(os.path.join(RAW, repo_dir, pattern), recursive=True)):
        yield from pq.read_table(f).to_pylist()


def msgs_ok(msgs):
    if not msgs or msgs[-1]["role"] != "assistant":
        return False
    for m in msgs:
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            return False
        if m["role"] == "assistant" and OTHER_MODEL.search(m["content"]):
            return False
    return True


def norm_msgs(msgs):
    return [{"role": m["role"], "content": m["content"].strip()} for m in msgs]


# ------------------------------------------------------------------ sources
def src_talk(repo_dir, rng, cap):
    out = []
    for r in rows(repo_dir, "data/train-*.parquet"):
        m = norm_msgs(r["messages"])
        if msgs_ok(m):
            out.append(m)
    rng.shuffle(out)
    return out[:cap] if cap else out


def src_koalpaca():
    out = []
    for r in rows("KoAlpaca-v1.1a"):
        q, a = (r["instruction"] or "").strip(), (r["output"] or "").strip()
        if q and a and len(a) > 10 and not OTHER_MODEL.search(a):
            out.append([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
    return out


def src_everyday():
    out = []
    for r in rows("everyday-conversations-llama3.1-2k", "data/train_sft-*.parquet"):
        m = norm_msgs([x for x in r["messages"] if x["role"] != "system"])
        if msgs_ok(m):
            out.append(m)
    return out


KO_RAG = ["다음 문서를 읽고 질문에 답하세요.\n\n{c}\n\n질문: {q}",
          "문서:\n{c}\n\n위 문서를 바탕으로 답해 주세요. {q}",
          "{c}\n\n이 글에 따르면, {q}",
          "참고 자료:\n{c}\n\n질문: {q}\n짧게 답해 주세요."]
EN_RAG = ["Read the document and answer the question.\n\n{c}\n\nQuestion: {q}",
          "Document:\n{c}\n\nBased on the document above, {q}",
          "{c}\n\nAccording to this text, {q}",
          "Context:\n{c}\n\nQuestion: {q}\nAnswer briefly."]
KO_NO = ["주어진 문서에는 그 질문에 대한 내용이 없습니다.", "이 문서만으로는 답을 알 수 없습니다. 문서에 관련 내용이 나오지 않아요.",
         "문서에서 해당 정보를 찾을 수 없습니다."]
EN_NO = ["The document does not contain the answer to that question.",
         "I can't answer that from this document; it doesn't mention it.",
         "That information is not in the given text."]


def src_qa(repo_dir, ko, rng, cap):
    rs = [{"title": r["title"], "context": r["context"], "question": r["question"], "answer": r["answers"]["text"][0]}
          for r in rows(repo_dir, "*/train-*.parquet")]
    return qa_convs(rs, ko, rng, cap)


def src_aihub_qa(rng, cap):
    if not os.path.exists(AIHUB_QA):
        print(f"  (skipping AI Hub 일반상식: {AIHUB_QA} not found)")
        return []
    import zipfile
    zf = zipfile.ZipFile(AIHUB_QA)
    d = json.loads(zf.read([n for n in zf.namelist() if n.endswith(".json")][0]).decode("utf-8"))
    rs = [{"title": a.get("title", ""), "context": p["context"], "question": q["question"], "answer": q["answers"][0]["text"]}
          for a in d["data"] for p in a["paragraphs"] for q in p["qas"] if q.get("answers")]
    return qa_convs(rs, True, rng, cap, no_frac=0.15)


EMO_SYS = ["사용자의 이야기를 공감하며 들어 주는 따뜻한 대화 상대입니다. 자연스러운 존댓말로 짧게 답하세요.",
           "당신은 고민 상담을 잘하는 AI입니다. 사용자의 감정을 먼저 알아주고, 부드럽게 질문하며 대화를 이어 가세요.",
           "친근하고 다정한 말투로 대화하세요."]
# replies that pretend to be a person (own family, body, past) do not fit an assistant
EMO_HUMAN = re.compile(r"저도 (예전에|어릴|학생|그런 적|그랬|경험)|제 (아내|남편|엄마|아빠|어머니|아버지|아이|딸|아들|친구|회사)|"
                       r"저희 (엄마|아빠|집|회사|가족)")


def _emo_dialogs(obj):
    """Yield the HS01/SS01/HS02/... dicts anywhere inside a parsed 감성대화 JSON."""
    if isinstance(obj, dict):
        if any(re.fullmatch(r"HS\d+", k) for k in obj):
            yield obj
        else:
            for v in obj.values():
                yield from _emo_dialogs(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _emo_dialogs(v)


def _emo_json_blobs(root):
    """Raw JSON bytes from *.json files and from zips (also zips inside zips) under root."""
    import io
    import zipfile

    def from_zip(zf, path):
        for n in zf.namelist():
            if n.lower().endswith(".json"):
                yield path + "/" + n, zf.read(n)
            elif n.lower().endswith(".zip"):
                yield from from_zip(zipfile.ZipFile(io.BytesIO(zf.read(n))), path + "/" + n)

    for d in sorted(glob.glob(root)):
        for f in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)):
            if f.lower().endswith(".json"):
                yield f, open(f, "rb").read()
            elif f.lower().endswith(".zip"):
                yield from from_zip(zipfile.ZipFile(f), f)


def src_aihub_emo(rng, cap):
    if not glob.glob(AIHUB_EMO):
        print(f"  (skipping AI Hub 감성대화: {AIHUB_EMO} not found)")
        return []
    out, seen, dropped = [], set(), 0
    for name, blob in _emo_json_blobs(AIHUB_EMO):
        if "valid" in name.lower() or "검증" in name:  # keep AI Hub's validation split out of training
            continue
        txt = blob.decode("utf-8-sig", errors="replace")
        for d in _emo_dialogs(json.loads(txt)):
            msgs = []
            for i in range(1, 10):
                h, s = (d.get(f"HS{i:02d}") or "").strip(), (d.get(f"SS{i:02d}") or "").strip()
                if not h or not s:
                    break
                msgs += [{"role": "user", "content": h}, {"role": "assistant", "content": s}]
            if not msgs:
                continue
            key = msgs[0]["content"]
            if key in seen:
                continue
            seen.add(key)
            if any(EMO_HUMAN.search(m["content"]) for m in msgs if m["role"] == "assistant"):
                dropped += 1
                continue
            if rng.random() < 0.5:
                msgs.insert(0, {"role": "system", "content": rng.choice(EMO_SYS)})
            out.append(msgs)
    rng.shuffle(out)
    print(f"  AI Hub 감성대화: {len(out):,} dialogues ({dropped:,} dropped as human-like)")
    return out[:cap] if cap else out


def qa_convs(rs, ko, rng, cap, no_frac=0.2):
    rs = [r for r in rs if r["question"].strip() and r["answer"].strip() and r["context"].strip()]
    rng.shuffle(rs)
    rs = rs[:cap]
    by_title = collections.defaultdict(list)
    for r in rs:
        by_title[r["title"]].append(r["context"])
    titles = list(by_title)
    out = []
    for r in rs:
        tpl = rng.choice(KO_RAG if ko else EN_RAG)
        q = r["question"].strip()
        if rng.random() < no_frac:  # unanswerable: a document from a different article
            t = rng.choice(titles)
            while t == r["title"] and len(titles) > 1:
                t = rng.choice(titles)
            c, a = rng.choice(by_title[t]), rng.choice(KO_NO if ko else EN_NO)
        else:
            c, a = r["context"], r["answer"].strip()
        out.append([{"role": "user", "content": tpl.format(c=c.strip(), q=q)}, {"role": "assistant", "content": a}])
    return out


CALL = re.compile(r"<<([^<>]*)>>")


def gsm8k_parts(ans, ko=False):
    """'12 x 2 = <<12*2=24>>24 pages' -> ['12 x 2 = ', {tool: '12*2', result: '24'}, ' pages']."""
    final = (lambda v: f"\n따라서 정답은 {v}입니다.") if ko else (lambda v: f"\nThe answer is {v}.")
    ans = re.sub(r"\n#### *(.+)$", lambda m: final(m.group(1).strip()), ans.strip())
    parts, pos = [], 0
    for m in CALL.finditer(ans):
        expr, _, want = m.group(1).partition("=")
        got = calc(expr)
        txt = ans[pos:m.start()]
        rest = ans[m.end():]
        ok = got is not None and want and rest.startswith(want.strip())
        try:
            ok = ok and abs(float(got) - float(want)) < 1e-6 * max(1.0, abs(float(want)))
        except ValueError:
            ok = False
        if ok:
            parts += [txt, {"tool": expr.strip(), "result": got}]
            pos = m.end() + len(want.strip())  # the result itself comes from the tool
        else:
            parts.append(txt)
            pos = m.end()
    parts.append(ans[pos:])
    return [p for p in parts if p != ""]


def src_gsm8k(repo_dir="gsm8k", pattern="main/train-*.parquet", ko=False):
    return [[{"role": "user", "content": r["question"].strip()},
             {"role": "assistant", "content": gsm8k_parts(r["answer"], ko)}]
            for r in rows(repo_dir, pattern) if r["question"] and r["answer"]]


def src_subset(pattern, rng, cap):
    """A smoltalk subset (same message format as smol-smoltalk)."""
    out = []
    for r in rows("smoltalk", pattern):
        m = norm_msgs(r["messages"])
        if msgs_ok(m):
            out.append(m)
    rng.shuffle(out)
    return out[:cap]


def src_ko_math(rng, cap):
    rs = [r for r in rows("orca-math-word-problems-193k-korean") if r["question"] and r["answer"]]
    rng.shuffle(rs)
    return [[{"role": "user", "content": r["question"].strip()}, {"role": "assistant", "content": r["answer"].strip()}]
            for r in rs[:cap]]


def src_arith(rng, n):
    """Arithmetic questions answered with the calculator, in Korean and English."""
    ops = [("+", "+", "더하기"), ("-", "-", "빼기"), ("×", "*", "곱하기"), ("÷", "/", "나누기")]
    ko_q = ["{a} {o} {b}는?", "{a} {o} {b} 계산해 줘", "{a} {w} {b}는 얼마야?", "{a}{o}{b}=?", "{a} {o} {b}의 값을 구하세요."]
    en_q = ["What is {a} {o} {b}?", "Calculate {a} {o} {b}.", "{a} {o} {b} = ?", "Can you compute {a} {o} {b}?"]
    out = []
    for _ in range(n):
        sym, py, word = rng.choice(ops)
        da, db = rng.randint(1, 6), rng.randint(1, 4)
        a, b = rng.randint(10 ** (da - 1), 10 ** da - 1), rng.randint(max(1, 10 ** (db - 1)), 10 ** db - 1)
        if py == "-" and rng.random() < 0.7:
            a, b = max(a, b), min(a, b)
        if py == "/" and rng.random() < 0.6:
            a = b * rng.randint(1, 999)  # exact division most of the time
        expr = f"{a}{py}{b}"
        res = calc(expr)
        ko = rng.random() < 0.55
        q = rng.choice(ko_q if ko else en_q).format(a=a, b=b, o=sym, w=word)
        pre = f"{a} {sym} {b} = "
        post = "입니다." if ko else "."
        if py == "/" and "." in res:
            post = "입니다. (소수점 아래 여섯째 자리까지 나타냈어요.)" if ko else ". (rounded to 6 decimal places)"
        out.append([{"role": "user", "content": q}, {"role": "assistant", "content": [pre, {"tool": expr, "result": res}, post]}])
    return out


def src_identity(rng):
    ko_name, en_name = IDENTITY["ko_name"], IDENTITY["en_name"]
    ko_me = f"저는 {ko_name}(이)라는" if ko_name else "저는"
    ko_a = [f"{ko_me} 작은 언어 모델이에요. 한국어와 영어 글로 처음부터 직접 학습되었고, 파라미터는 약 2억 7천만 개예요. "
            "크기가 작아서 사실을 틀리게 말할 때가 있으니 중요한 내용은 꼭 확인해 주세요.",
            f"{ko_me} 한국어와 영어로 대화할 수 있는 AI 어시스턴트예요. 개인이 RTX 3070 그래픽카드 한 장으로 처음부터 학습시킨 "
            "약 2억 7천만 파라미터 모델이에요. 무엇을 도와드릴까요?",
            f"{ko_me} 소형 언어 모델 기반의 어시스턴트예요. 계산이 필요하면 계산기 도구를 쓰고, 모르는 건 모른다고 말하려고 노력해요."]
    en_me = f"I'm {en_name}, a" if en_name else "I'm a"
    en_a = [f"{en_me} small language model trained from scratch on Korean and English text. I have about 270 million "
            "parameters, so I can get facts wrong; please double-check anything important.",
            f"{en_me} small AI assistant that speaks Korean and English. I was trained from scratch by an individual "
            "on a single RTX 3070 GPU. How can I help?",
            f"{en_me} compact chat model. I use a calculator tool for arithmetic and try to say so when I don't know something."]
    ko_q = ["너는 누구야?", "자기소개 해 줘", "넌 뭐야?", "당신은 누구인가요?", "너 이름이 뭐야?", "누가 너를 만들었어?",
            "너는 ChatGPT야?", "어떤 모델이야?", "안녕! 너는 누구니?", "너 GPT야?"]
    en_q = ["Who are you?", "Introduce yourself.", "What are you?", "What's your name?", "Who made you?",
            "Are you ChatGPT?", "Which model are you?", "Hi! Who am I talking to?", "Are you GPT-4?"]
    greet = [("안녕", "안녕하세요! 무엇을 도와드릴까요?"), ("안녕하세요", "안녕하세요! 궁금한 게 있으면 편하게 물어보세요."),
             ("hi", "Hello! How can I help you today?"), ("Hello", "Hi there! What can I do for you?"),
             ("고마워", "천만에요! 더 필요한 게 있으면 말씀해 주세요."), ("Thanks!", "You're welcome! Anything else?")]
    out = []
    for _ in range(3):
        for q in ko_q:
            out.append([{"role": "user", "content": q}, {"role": "assistant", "content": rng.choice(ko_a)}])
        for q in en_q:
            out.append([{"role": "user", "content": q}, {"role": "assistant", "content": rng.choice(en_a)}])
        for q, a in greet:
            out.append([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
    return out


# ------------------------------------------------------------------ system prompts
# The chat data has system prompts mostly as task instructions ("rewrite this more formally"). These
# sources teach following a system prompt for a persona, a name, the reply language and the reply style.
NAMES = ["하늘", "별이", "도담", "다온", "루나", "새봄", "한결", "아라", "Nova", "Mira", "Juno", "Kai", "Lena", "Rio"]
GENERIC_KO = ["당신은 친절하고 유능한 AI 어시스턴트입니다.", "당신은 사용자를 돕는 AI 비서입니다. 정확하고 이해하기 쉽게 답하세요.",
              "질문에 성실하고 정확하게 답하세요.", "당신은 도움이 되는 한국어 AI 어시스턴트예요.", "친절하게 답변해 주세요."]
GENERIC_EN = ["You are a helpful assistant.", "You are a friendly and knowledgeable AI assistant.",
              "Answer the user's questions accurately and clearly.", "You are a helpful, honest assistant."]


def _ieyo(name):
    """'하늘' -> '하늘이에요', '별이' -> '별이예요' (Korean particle depends on the final consonant)."""
    c = name[-1]
    if "가" <= c <= "힣":
        return name + ("이에요" if (ord(c) - 0xAC00) % 28 else "예요")
    return name + ("예요" if c.lower() in "aeiouy" else "이에요")


def src_systemchats(rng, cap):
    """smoltalk systemchats-30k: personas and style rules in the system prompt, kept over several turns."""
    return src_subset("data/systemchats-30k/*.parquet", rng, cap)


def src_lang_switch(rng, n):
    """'Always answer in English' with a Korean question, and the reverse. smol-koreantalk keeps the English
    original of every message (content_en), so both languages of the same reply exist."""
    out = []
    for f in sorted(glob.glob(os.path.join(RAW, "smol-koreantalk", "data/train-*.parquet")))[-2:]:
        for r in pq.read_table(f).to_pylist():
            ms = r["messages"]
            if len(ms) != 2 or ms[0]["role"] != "user" or not all(m.get("content_en") and m.get("content") for m in ms):
                continue
            if OTHER_MODEL.search(ms[1]["content_en"]) or len(ms[1]["content"]) > 3000:
                continue
            out.append(ms)
    rng.shuffle(out)
    convs = []
    to_en = ["항상 영어로만 답하세요.", "Always reply in English, whatever language the user writes in.",
             "답변은 반드시 영어로 작성해 주세요.", "Respond in English."]
    to_ko = ["항상 한국어로 답하세요.", "Always reply in Korean.", "사용자가 영어로 말해도 답변은 한국어로 해 주세요.",
             "Respond only in Korean (한국어)."]
    for i, ms in enumerate(out[:n]):
        if i % 2 == 0:
            convs.append([{"role": "system", "content": rng.choice(to_en)},
                          {"role": "user", "content": ms[0]["content"].strip()},
                          {"role": "assistant", "content": ms[1]["content_en"].strip()}])
        else:
            convs.append([{"role": "system", "content": rng.choice(to_ko)},
                          {"role": "user", "content": ms[0]["content_en"].strip()},
                          {"role": "assistant", "content": ms[1]["content"].strip()}])
    return convs


def src_persona(rng, n):
    """A name and role given in the system prompt are used when asked who it is."""
    sys_ko = ["너의 이름은 {n}야. 사용자를 친절하게 도와줘.", "당신은 '{n}'라는 이름의 AI 어시스턴트입니다.",
              "이름: {n}\n역할: 사용자의 질문에 답하는 도우미", "당신의 이름은 {n}입니다. {role}"]
    sys_en = ["You are {n}, a helpful assistant.", "Your name is {n}. {role_en}", "Name: {n}\nRole: a friendly AI assistant"]
    roles = [("요리를 잘 아는 요리 도우미예요.", "a cooking assistant", "요리"), ("수학 공부를 돕는 선생님이에요.", "a math tutor", "수학 공부"),
             ("여행 계획을 돕는 안내원이에요.", "a travel planner", "여행 계획"), ("코딩을 도와주는 프로그래밍 도우미예요.", "a coding helper", "코딩"),
             ("일상 대화를 나누는 친구 같은 도우미예요.", "a friendly companion", "이런저런 이야기")]
    q_ko = ["너 이름이 뭐야?", "자기소개 해 줘", "넌 누구야?", "안녕! 너는 누구니?", "이름이 뭐예요?", "당신은 누구인가요?"]
    q_en = ["What's your name?", "Who are you?", "Introduce yourself.", "Hi! Who am I talking to?"]
    out = []
    for _ in range(n):
        name = rng.choice(NAMES)
        r_ko, r_en, topic = rng.choice(roles)
        with_role = rng.random() < 0.5
        if rng.random() < 0.6:
            tpl = rng.choice(sys_ko)
            sys_ = tpl.format(n=name, role=r_ko if with_role else "친절하게 답하세요.")
            a = f"제 이름은 {_ieyo(name)}. " + (f"{topic}에 관한 거라면 뭐든 물어보세요!" if with_role and "{role}" in tpl
                                              else "무엇을 도와드릴까요?")
            q = rng.choice(q_ko)
        else:
            tpl = rng.choice(sys_en)
            sys_ = tpl.format(n=name, role_en=f"You are {r_en}." if with_role else "Be friendly and concise.")
            a = f"I'm {name}. " + (f"I'm {r_en}, so feel free to ask me anything about it!" if with_role and "{role_en}" in tpl
                                    else "How can I help you today?")
            q = rng.choice(q_en)
        out.append([{"role": "system", "content": sys_}, {"role": "user", "content": q}, {"role": "assistant", "content": a}])
    return out


def add_generic_system(srcs, rng, frac=0.08):
    """Give some ordinary conversations a plain system prompt, so that having one changes nothing else."""
    n = 0
    for k, lang in [("ko_talk", "ko"), ("en_talk", "en"), ("koalpaca", "ko"), ("ko_math", "ko"), ("en_math", "en"),
                    ("code", "en"), ("everyday", "en"), ("gsm8k_ko", "ko")]:
        for c in srcs.get(k, []):
            if c[0]["role"] != "system" and rng.random() < frac:
                c.insert(0, {"role": "system", "content": rng.choice(GENERIC_KO if lang == "ko" else GENERIC_EN)})
                n += 1
    print(f"  added a generic system prompt to {n:,} conversations", flush=True)


def load_all(seed=1234, quick=0):
    rng = random.Random(seed)
    if quick:  # small test build
        for k in MIX:
            MIX[k] = quick
    srcs = {}
    print("loading sources...", flush=True)
    srcs["ko_talk"] = src_talk("smol-koreantalk", rng, MIX["ko_talk"])
    srcs["en_talk"] = src_talk("smol-smoltalk", rng, MIX["en_talk"])
    srcs["koalpaca"] = src_koalpaca()
    srcs["everyday"] = src_everyday()
    srcs["korquad"] = src_qa("squad_kor_v1", True, rng, MIX["korquad"])
    srcs["squad"] = src_qa("squad", False, rng, MIX["squad"])
    srcs["aihub_qa"] = src_aihub_qa(rng, MIX["aihub_qa"])
    srcs["aihub_emo"] = src_aihub_emo(rng, MIX["aihub_emo"])
    srcs["gsm8k"] = src_gsm8k()
    srcs["gsm8k_ko"] = src_gsm8k("gsm8k-ko", "data/train-*.parquet", ko=True)
    srcs["ko_math"] = src_ko_math(rng, MIX["ko_math"])
    srcs["en_math"] = src_subset("data/metamathqa-50k/*.parquet", rng, MIX["en_math"])
    srcs["code"] = src_subset("data/self-oss-instruct/*.parquet", rng, MIX["code"])
    srcs["arith"] = src_arith(rng, MIX["arith"])
    srcs["identity"] = src_identity(rng)
    srcs["systemchats"] = src_systemchats(rng, MIX["systemchats"])
    srcs["lang_switch"] = src_lang_switch(rng, MIX["lang_switch"])
    srcs["persona"] = src_persona(rng, MIX["persona"])
    for k, v in srcs.items():
        cap = MIX.get(k)
        if cap:
            srcs[k] = v[:cap]
        print(f"  {k:9s} {len(srcs[k]):8,d} conversations", flush=True)
    add_generic_system(srcs, rng)
    return srcs


# ------------------------------------------------------------------ build
def tokenize(fmt, convs, batch=4096):
    """-> list of (ids np.uint16, mask np.uint8); long conversations are cut after the last assistant turn
    that fits in SEQ+1 tokens, and dropped if even the first does not fit."""
    out, dropped, cut = [], 0, 0
    for i in range(0, len(convs), batch):
        chunk = convs[i:i + batch]
        plans = [fmt.plan(c) for c in chunk]
        texts = [p for pl in plans for k, p, _ in pl if k == "text"]
        enc = [e.ids for e in fmt.tok.encode_batch([t for t in texts])] if texts else []
        j = 0
        for c, pl in zip(chunk, plans):
            n = sum(1 for k, _, _ in pl if k == "text")
            ids, mask, ends = fmt.render(c, enc[j:j + n])
            j += n
            if len(ids) > SEQ + 1:
                fit = [e for e in ends if e <= SEQ + 1]
                if not fit:
                    dropped += 1
                    continue
                ids, mask = ids[:fit[-1]], mask[:fit[-1]]
                cut += 1
            out.append((np.array(ids, dtype=np.uint16), np.array(mask, dtype=np.uint8)))
    return out, dropped, cut


def write_split(name, items):
    ids = np.concatenate([a for a, _, _ in items]) if items else np.zeros(0, np.uint16)
    mask = np.concatenate([m for _, m, _ in items]) if items else np.zeros(0, np.uint8)
    off = np.zeros(len(items) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(a) for a, _, _ in items])
    src = np.array([s for _, _, s in items], dtype=np.uint8)
    ids.tofile(os.path.join(OUT, f"{name}_ids.bin"))
    mask.tofile(os.path.join(OUT, f"{name}_mask.bin"))
    np.save(os.path.join(OUT, f"{name}_off.npy"), off)
    np.save(os.path.join(OUT, f"{name}_src.npy"), src)


def cmd_download(args):
    from huggingface_hub import hf_hub_download
    for repo, files in DOWNLOADS:
        for f in files:
            p = hf_hub_download(repo, f, repo_type="dataset", local_dir=os.path.join(RAW, repo.split("/")[1]))
            print(f"ok {p} ({os.path.getsize(p) / 2**20:.0f} MB)", flush=True)


def cmd_build(args):
    global SEQ
    SEQ = args.seq
    os.makedirs(OUT, exist_ok=True)
    tok = load_tokenizer()
    fmt = ChatFormat(tok)
    srcs = load_all(args.seed, args.quick)
    names = list(srcs)
    rng = random.Random(args.seed + 1)
    train, val, stats = [], [], {}
    for si, n in enumerate(names):
        items, dropped, cut = tokenize(fmt, srcs[n])
        rng.shuffle(items)
        n_val = min(args.val_per_source, len(items) // 50)
        val += [(a, m, si) for a, m in items[:n_val]]
        train += [(a, m, si) for a, m in items[n_val:]]
        tr = items[n_val:]
        stats[n] = {"conversations": len(tr), "val": n_val, "tokens": int(sum(len(a) for a, _ in tr)),
                    "trained_tokens": int(sum(int(m.sum()) for _, m in tr)), "dropped_too_long": dropped, "cut": cut}
        print(f"  {n:9s} {len(tr):8,d} conv | {stats[n]['tokens'] / 1e6:7.1f}M tok "
              f"({stats[n]['trained_tokens'] / 1e6:6.1f}M trained) | dropped {dropped}, cut {cut}", flush=True)
    rng.shuffle(train)
    write_split("train", train)
    write_split("val", val)
    tot = sum(s["tokens"] for s in stats.values())
    meta = {"sources": names, "stats": stats, "seq_len": SEQ, "train_conversations": len(train),
            "val_conversations": len(val), "train_tokens": tot, "identity": IDENTITY, "mix": MIX}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"done: {len(train):,} train / {len(val):,} val conversations, {tot / 1e6:.0f}M tokens -> {OUT}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    b = sub.add_parser("build")
    b.add_argument("--seed", type=int, default=1234)
    b.add_argument("--val_per_source", type=int, default=200)
    b.add_argument("--quick", type=int, default=0, help="test: at most N conversations per source")
    b.add_argument("--seq", type=int, default=SEQ, help="model context length (2048 for the plain base model)")
    a = ap.parse_args()
    {"download": cmd_download, "build": cmd_build}[a.cmd](a)
