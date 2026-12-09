"""트랙 B ① 후보 만들기: 초록에서 '배울 만한 표현' 후보를 규칙(코드)으로 뽑는다. LLM을 쓰지 않는다.

후보는 모두 초록에서 그대로 잘라 낸 문자열이라 '원문에 없음', '대소문자 다름' 실패가 생기지 않는다.
평가 라벨은 문법 패턴이 가장 많다 (사이트 공개 통계). 그래서 아래 종류를 짧게(대개 1~4단어) 뽑는다.

종류(type)와 기본 우선순위(prio, 작을수록 먼저):
  relative     관계사·의문사: whose, whereby, in which, where ...           1
  frame        고정 구: in terms of, as well as, give rise to ...          1
  prep         단어 + 전치사: consistent with, depend on, due to ...         2
  rhetorical   주장·결과 틀: we show that, suggesting that ...               2
  to_inf       to부정사 틀: allow us to, is able to, in order to ...        2
  comparison   비교: larger than, than that of, as X as ...                  2
  participle   분사구문: , leading to / , using ...                          2
  discourse    연결어: However, In addition, In contrast ...                 2
  passive      조동사·수동: can be used, has been shown, is obtained by ...   3
  conj         접속사 한 단어: whereas, although, while ...                   3
  role         play a key role in, one of the most                         1
  exist        there is / there exists                                     2
  colloc       학술 연어(부사+분사): widely used, closely related to          3
  adv_pp       그 밖의 부사+분사 (빈칸 채우기 전용)                            -
  perfect      현재완료: has attracted, have become                          3
  phrasal      동사 + 불변화사: carried out, set up                           3
  general      모양만 보고 뽑는 단어+전치사 등                                 4
  noun_prep    추상명사 + 전치사 (빈칸 채우기 전용)                            -

사용 (통계와 예시 출력):
    python task1/candidates.py --split eval --show 3
"""
import argparse
import re
from collections import Counter

from common import EVAL_PAPERS, EXAMPLE_PAPERS, FUNCTION_WORDS, read_jsonl

B = r"(?<![A-Za-z0-9])"   # 단어 시작
E = r"(?![A-Za-z0-9])"    # 단어 끝


# ---------------------------------------------------------------- 어형 만들기
def verb_forms(v):
    """규칙 활용만 만든다 (불규칙은 사전에 직접 적는다)."""
    out = {v}
    if v.endswith(("s", "sh", "ch", "x", "z")):
        out.add(v + "es")
    elif v.endswith("y") and v[-2:-1] not in "aeiou":
        out.add(v[:-1] + "ies")
    else:
        out.add(v + "s")
    if v.endswith("e"):
        out |= {v + "d", v[:-1] + "ing"}
    elif v.endswith("y") and v[-2:-1] not in "aeiou":
        out |= {v[:-1] + "ied", v + "ing"}
    else:
        out |= {v + "ed", v + "ing"}
    return out


def alt(words):
    return "(?:" + "|".join(sorted((re.escape(w) for w in words), key=len, reverse=True)) + ")"


# ---------------------------------------------------------------- 사전
# V: 동사(활용형 자동), A: 형용사·분사(그대로), N: 명사(복수형 자동). '|'는 전치사 여러 개.
PREP_LEXICON = """
V:depend on|upon       V:rely on|upon        V:focus on            V:act on|as           V:build on|upon
V:draw on|upon         V:concentrate on      V:impose on           V:comment on          V:elaborate on
V:contribute to        V:lead to             V:refer to            V:apply to            V:respond to
V:correspond to        V:belong to           V:adapt to            V:attribute to        V:compare with|to
V:consist of           V:deal with           V:interact with       V:cope with           V:agree with
V:associate with       V:couple to|with      V:benefit from        V:arise from          V:stem from
V:result from|in       V:derive from         V:differ from         V:suffer from         V:emerge from
V:account for          V:allow for           V:search for          V:call for            V:aim at
V:point to             V:serve as            V:regard as           V:treat as            V:view as
V:identify as          V:interpret as        V:describe as         V:characterize by     V:characterise by
V:motivate by          V:inspire by          V:determine by        V:dominate by         V:accompany by
V:replace by|with      V:combine with        V:equip with          V:endow with          V:provide with
V:contrast with        V:coincide with       V:compete with        V:scale with|as       V:vary with
V:increase with        V:decrease with       V:participate in      V:engage in           V:succeed in
V:lie in               V:invest in           V:transform into      V:convert into        V:split into
V:divide into          V:decompose into      V:incorporate into    V:translate into      V:focus attention on
V:resort to            V:amount to           V:relate to           V:connect to|with     V:link to|with
V:restrict to          V:limit to            V:extend to           V:generalize to       V:generalise to
V:reduce to            V:converge to         V:tend to             V:lend itself to      V:pertain to
V:approach to          V:prevent from        V:distinguish between|from
V:choose from|between  V:switch between|to   V:operate on|in       V:base on             V:center on|around
V:centre on|around     V:insist on           V:improve on|upon     V:expand on|upon      V:capitalize on
V:hinge on             V:shed light on       V:cast light on       V:put forward         V:carry out
V:point out            V:figure out          V:set up              V:make up             V:give up
A:driven by            A:governed by         A:caused by           A:induced by          A:mediated by
A:known as|for         A:referred to as      A:termed              A:so-called           A:built on|upon
A:consistent with      A:compatible with     A:associated with     A:concerned with      A:familiar with
A:faced with           A:different from      A:distinct from       A:independent of      A:aware of
A:capable of           A:characteristic of   A:indicative of       A:representative of   A:typical of
A:free of|from         A:full of             A:rich in             A:interested in       A:involved in
A:inherent in|to       A:invariant under|to  A:dependent on|upon   A:contingent on|upon  A:conditioned on
A:focused on           A:superior to         A:inferior to         A:prior to            A:due to
A:owing to             A:thanks to           A:according to        A:close to            A:next to
A:relative to          A:prone to            A:subject to          A:sensitive to        A:robust to|against
A:resistant to         A:immune to           A:similar to          A:equal to            A:equivalent to
A:identical to         A:comparable to|with  A:proportional to     A:related to          A:relevant to
A:crucial for|to       A:essential for|to    A:important for       A:necessary for       A:sufficient for
A:responsible for      A:suitable for        A:available for|to    A:useful for          A:applicable to
A:adequate for         A:accessible to       A:limited to|by       A:restricted to       A:devoted to
A:dedicated to         A:attributed to       A:compared to|with    A:based on|upon       A:able to
A:unable to            A:likely to           A:unlikely to         A:attached to         A:exposed to
A:opposed to           A:analogous to        A:orthogonal to       A:perpendicular to    A:parallel to
A:tailored to|for      A:specific to         A:central to          A:key to              A:amenable to
A:insensitive to       A:susceptible to      A:vulnerable to       A:accurate to         A:valid for
A:essential in         A:effective in|for    A:successful in       A:interested in       A:embedded in
A:rooted in            A:reflected in        A:evident in|from     A:apparent in|from    A:present in
A:absent in|from       A:common in|to        A:prevalent in        A:abundant in         A:deficient in
N:effect of|on         N:impact of|on        N:influence of|on     N:role of|in          N:emphasis on
N:constraint on        N:limit on|of         N:bound on|for        N:access to           N:approach to
N:solution to|of       N:contribution to|of  N:response to         N:alternative to      N:extension to|of
N:relation to|between  N:relationship between N:interplay between  N:trade-off between   N:tradeoff between
N:distinction between  N:connection between|to N:difference between N:correlation between|with
N:agreement with       N:consistency with    N:interaction with|between N:insight into   N:evidence for|of
N:need for             N:demand for          N:basis for|of        N:framework for       N:requirement for
N:condition for        N:criterion for       N:reason for          N:explanation for|of  N:mechanism for|of
N:potential for        N:ability to          N:capacity to|for     N:tendency to         N:attempt to|at
N:effort to            N:way to|of           N:key to              N:dependence on|of    N:reliance on
N:focus on             N:sensitivity to      N:robustness to|against N:resistance to     N:exposure to
N:transition to|from   N:change in|of        N:increase in|of      N:decrease in|of      N:reduction in|of
N:improvement in|over|on N:advance in|of     N:progress in|on|toward|towards N:interest in
N:application to|of|in N:introduction to|of  N:comparison with|of|between N:implication for|of
N:challenge for|of     N:threat to           N:barrier to          N:obstacle to         N:route to
N:pathway to           N:gateway to          N:means of            N:knowledge of|about  N:understanding of
N:information about|on N:research on|into    N:study of|on         N:analysis of         N:description of
N:origin of            N:nature of           N:presence of         N:absence of          N:existence of
N:onset of             N:emergence of        N:formation of        N:evolution of        N:behavior of
N:behaviour of         N:properties of       N:feature of          N:aspect of           N:function of
"""

FRAMES = """
in terms of | as a function of | with respect to | with regard to | in the presence of | in the absence of
on the basis of | in the context of | in the case of | in the limit of | in the form of | in the vicinity of
on the order of | of the order of | at the expense of | by means of | by way of | as a result of
as a consequence of | a wide range of | a broad range of | a wide variety of | a variety of | a number of
a large number of | a small number of | a series of | a class of | a family of | a set of | the majority of
regardless of | irrespective of | instead of | because of | in spite of | in favor of | in favour of
in view of | with the aid of | with the help of | in the framework of | within the framework of
as well as | such as | rather than | other than | as long as | as soon as | as far as
so that | such that | so as to | in order to | even though | even if | whether or not | provided that
given that | not only | but also | at least | at most | at the same time | in particular
in general | in practice | in principle | in fact | in turn | in part | to date | so far | as such
on average | by contrast | by construction | by definition | in detail | for instance | for example
in addition to | in contrast to | in contrast with | as opposed to | in comparison with | in comparison to
in accordance with | in agreement with | in line with | in response to | in relation to | together with
along with | apart from | aside from | close to that of | similar to that of
on the other hand | to this end | in this regard | in other words | for the first time | in recent years
a growing body of | a great deal of | the fact that | in the sense that | in such a way that | is yet to
has yet to | have yet to | remains to be | remain to be | it turns out | turns out to be | turn out to be
take into account | takes into account | taking into account | taken into account | into account
gives rise to | give rise to | giving rise to | gave rise to | given rise to | sheds light on | shed light on
shedding light on | paves the way | pave the way | paving the way | paved the way | makes use of | make use of
making use of | made use of | take advantage of | takes advantage of | taking advantage of | keep track of
plays a role in | play a role in | playing a role in | played a role in | is due to | are due to
was due to | were due to | is attributed to | are attributed to | it is well known that | is well known
it is known that | it is shown that | it is found that | it is argued that | it is proposed that
it is possible to | it is necessary to | it is important to | it is difficult to | it is natural to
it is convenient to | it is shown | we argue that | as expected | as predicted | as shown | as a result
as a consequence | in conclusion | in summary | to summarize | last but not least | on one hand
""".replace("\n", "|")

DISCOURSE = """However Moreover Furthermore Therefore Thus Hence Nevertheless Nonetheless Additionally Conversely
Consequently Instead Finally Lastly Specifically Meanwhile Indeed Overall Notably Importantly Interestingly
Surprisingly Remarkably Similarly Likewise Alternatively Here First Second Third Firstly Secondly Thirdly
Subsequently Besides Accordingly Otherwise Still Yet Generally Typically Recently Traditionally Previously
Ultimately Unfortunately Fortunately Crucially Further Next Then Altogether Clearly Naturally""".split()
DISCOURSE_MULTI = ["In addition", "In contrast", "By contrast", "As a result", "As a consequence", "In particular",
                   "On the other hand", "To this end", "In this paper", "In this work", "In this letter",
                   "In this study", "In this article", "In this note", "In this thesis", "In this review",
                   "In summary", "In conclusion", "To summarize", "In practice", "In fact", "In turn",
                   "In general", "For example", "For instance", "At the same time", "In other words",
                   "On the one hand", "Taken together", "Put differently", "More importantly",
                   "More specifically", "More generally", "More precisely", "Most importantly", "As such",
                   "Along these lines", "With this in mind", "In this regard", "To our knowledge",
                   "To the best of our knowledge", "In recent years", "Over the past decade", "As expected"]

IRREG_PP = set("""shown known given found seen made taken done built chosen drawn grown thought understood held
kept left lost meant met paid put read run said sent set shot sought spent split spread stood struck taught told
won written broken driven proven hidden forgotten frozen spoken stolen woken beaten bitten eaten fallen risen
shaken worn born borne laid led lit bound brought bought caught fought sold felt dealt""".split())

REPORT_VERBS = ("show demonstrate find prove argue propose present introduce report observe conclude establish "
                "investigate study develop derive obtain discuss describe consider address explore examine analyze "
                "analyse provide suggest identify compute calculate construct extend review outline determine "
                "evaluate estimate predict reveal confirm illustrate highlight emphasize emphasise note show").split()
THAT_VERBS = ("suggest indicate imply show demonstrate reveal confirm ensure assume predict argue claim prove "
              "find conclude note observe establish verify state require hypothesize hypothesise posit").split()
TO_HEADS = ("allow enable permit help force require cause encourage motivate prompt").split()
TO_VERBS = ("aim seek attempt tend fail appear seem manage strive need wish choose continue remain begin start "
            "serve try proceed propose intend plan hope expect promise decide refuse struggle").split()
BE_ADJ_TO = ("able unable likely unlikely expected found shown known assumed believed predicted required needed "
             "designed used supposed thought said considered reported certain sure bound set free ready willing "
             "difficult easy possible impossible necessary").split()
NOT_ING = set("""thing things string strings ring rings spring springs king during nothing something anything
everything bring sing sting swing wing wings ceiling morning evening building buildings setting settings
meaning meanings training learning funding ending beginning heading timing sibling coupling""".split())
NOT_PP = {"often", "even", "then", "when", "open", "seven", "eleven", "between", "need"}
PREPS = set("of in on at by for with from to into onto upon about through over under between among within without "
            "toward towards via across against along around beyond".split())

TYPE_PRIO = {"relative": 1, "frame": 1, "prep": 2, "rhetorical": 2, "to_inf": 2, "comparison": 2,
             "participle": 2, "discourse": 2, "passive": 3, "conj": 3, "prep_n": 3, "general": 4,
             "exist": 2, "role": 1, "adv_pp": 3, "perfect": 3, "phrasal": 3, "noun_prep": 4,
             "colloc": 3}
# 한 종류가 상위 10개를 독차지하지 않게 (넘친 것은 다른 후보를 다 본 뒤에 채운다)
TYPE_CAP = {"rhetorical": 3, "discourse": 2, "conj": 2, "passive": 3, "prep_n": 3, "adv_pp": 2, "colloc": 2, "perfect": 2,
            "exist": 2}


def _lexicon_patterns():
    pats = []
    entries = re.findall(r"([VAN]):(.+?)(?=\s+[VAN]:|\s*$)", PREP_LEXICON.strip().replace("\n", " "))
    for kind, body in entries:
        body = body.strip()
        words = body.split()
        if "|" in words[-1] or words[-1] in PREPS or len(words) > 1:
            preps = words[-1].split("|")
            head = words[:-1]
        else:
            preps, head = [], words
        if not head:  # 한 단어 항목 (예: A:termed)
            head, preps = [preps[0]], []
        first, rest = head[0], head[1:]
        if kind == "V":
            firsts = verb_forms(first)
            if first == "lead":
                firsts |= {"led"}
            if first == "build":
                firsts |= {"built"}
            if first in ("shed", "cast", "put", "set"):
                firsts = {first, first + "s", first + ("ting" if first.endswith("t") else "ding")}
            if first == "lie":
                firsts = {"lie", "lies", "lying", "lay"}
            if first == "make":
                firsts = {"make", "makes", "made", "making"}
            if first == "give":
                firsts = {"give", "gives", "gave", "given", "giving"}
            if first == "draw":
                firsts = {"draw", "draws", "drew", "drawn", "drawing"}
            if first == "choose":
                firsts = {"choose", "chooses", "chose", "chosen", "choosing"}
            head_re = alt(firsts) + "".join(r"\s+" + re.escape(w) for w in rest)
        elif kind == "N":
            last = head[-1]
            plural = last[:-1] + "ies" if last.endswith("y") and last[-2] not in "aeiou" else (
                last + "es" if last.endswith(("s", "sh", "ch", "x")) else last + "s")
            head_re = "".join(re.escape(w) + r"\s+" for w in head[:-1]) + alt({last, plural})
        else:
            head_re = r"\s+".join(re.escape(w) for w in head)
        full = head_re + (r"\s+" + alt(preps) if preps else "")
        pats.append(("prep_n" if kind == "N" else "prep", re.compile(B + full + E, re.IGNORECASE)))
    return pats


def _compile():
    pats = []
    frames = [f.strip() for f in FRAMES.split("|") if f.strip()]
    pats.append(("frame", re.compile(B + alt(frames).replace(r"\ ", r"\s+") + E, re.IGNORECASE)))
    pats += _lexicon_patterns()
    pats.append(("relative", re.compile(B + r"(?:in|by|of|for|from|on|at|to|with|through|under|via|during|among|"
                                        r"across|over|between|within|upon|into|beyond)\s+(?:which|whom|whose)" + E)))
    pats.append(("relative", re.compile(B + r"(?:whose|whom|whereby|wherein|whereas|where|whereupon|wherever|"
                                        r"whenever|whichever|whatever|how\s+to|whether)" + E)))
    pats.append(("relative", re.compile(r"(?<=,\s)which" + E)))
    pats.append(("rhetorical", re.compile(B + r"[Ww]e\s+(?:also\s+|further\s+|then\s+|first\s+|here\s+|now\s+|"
                                          r"therefore\s+|thus\s+|finally\s+|briefly\s+|instead\s+)?" +
                                          alt({f for v in REPORT_VERBS for f in verb_forms(v)} | {"found"}) +
                                          r"(?:\s+(?:that|how|whether|why))?" + E)))
    pats.append(("rhetorical", re.compile(B + alt({f for v in THAT_VERBS for f in verb_forms(v)} | {"found"}) +
                                          r"\s+that" + E, re.IGNORECASE)))
    pats.append(("rhetorical", re.compile(B + r"(?:[Tt]his|[Tt]he\s+present|[Oo]ur)\s+(?:paper|work|letter|"
                                          r"article|study|note|thesis|review|analysis|results|findings|approach|"
                                          r"method|framework)\s+" +
                                          alt({f for v in REPORT_VERBS + THAT_VERBS for f in verb_forms(v)}) +
                                          r"(?:\s+that)?" + E)))
    pats.append(("to_inf", re.compile(B + alt({f for v in TO_HEADS for f in verb_forms(v)} | {"led"}) +
                                      r"(?:\s+(?:us|one|them|users|researchers|it|him|her))?\s+to" + E,
                                      re.IGNORECASE)))
    pats.append(("to_inf", re.compile(B + r"(?:is|are|was|were|be|been|being)\s+(?:not\s+)?" + alt(BE_ADJ_TO) +
                                      r"\s+to" + E)))
    pats.append(("to_inf", re.compile(B + alt({f for v in TO_VERBS for f in verb_forms(v)} |
                                              {"sought", "chose", "began", "begun", "ought"}) + r"\s+to" + E,
                                      re.IGNORECASE)))
    pats.append(("comparison", re.compile(B + r"(?:[A-Za-z]+er|more|less|fewer|rather|other|worse|better)\s+than"
                                          r"(?:\s+(?:that|those)\s+of)?" + E)))
    pats.append(("comparison", re.compile(B + r"than\s+(?:that|those)\s+of" + E)))
    pats.append(("comparison", re.compile(B + r"as\s+[a-z]+\s+as" + E)))
    pats.append(("comparison", re.compile(B + r"the\s+same\s+as" + E)))
    pats.append(("passive", re.compile(B + r"(?:can|could|may|might|must|should|will|would|cannot)\s+"
                                       r"(?:not\s+|also\s+|only\s+|thus\s+|then\s+|therefore\s+|still\s+|easily\s+)?"
                                       r"be\s+[a-z]+" + E)))
    pats.append(("passive", re.compile(B + r"(?:has|have|had)\s+(?:not\s+|also\s+|recently\s+|already\s+)?"
                                       r"been\s+[a-z]+" + E)))
    pats.append(("passive", re.compile(B + r"(?:is|are|was|were)\s+(?:[a-z]+ly\s+)?[a-z]+(?:ed|en|wn)\s+"
                                       r"(?:by|as|in|with|from|for|on|at|through|via|using)" + E)))
    pats.append(("conj", re.compile(B + r"(?:although|though|whereas|despite|unless|whilst|albeit|nevertheless|"
                                    r"therefore|thus|hence|however|moreover|furthermore|consequently)" + E)))
    pats.append(("conj", re.compile(r"(?<=,\s)(?:while|since|because)" + E)))
    return pats


PATTERNS = None


def _participle_ok(word):
    return len(word) > 4 and word.lower() not in NOT_ING


def _math_spans(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\$[^$]*\$|\\\(.*?\\\)", text)]


def _sentence_start(text, i):
    prev = text[:i].rstrip()
    return prev == "" or prev[-1] in ".!?;:"


GEN_PREPS = "of to with from on in for by into as about between against upon through over toward towards within"
ADJ_SUFFIX = ("ive", "ent", "ant", "able", "ible", "ful", "less", "ous", "ical", "ary", "atory", "ial")
# 추상명사 꼴 (명사 + 전치사 후보). 주제 명사와 구별하려고 접미사가 분명한 것만
NOUN_SUFFIX = ("tion", "sion", "ment", "ence", "ance", "ity", "ness", "ency", "ancy", "ship")
# 모델에게 보여 주지 않고, 10개를 못 채운 논문의 맨 마지막 빈칸 채우기로만 쓰는 종류.
# (7번: noun_prep, 8번: adv_pp 를 모델에게 보여 주면 주제 묘사 쪽으로 끌려 점수가 내려갔다)
FILLER_TYPES = {"noun_prep", "adv_pp", "colloc"}  # colloc: 10번에서 모델에게 보여 줘도 이득 없음(-0.1)
# adv_pp 중 분야와 상관없이 쓰는 학술 연어만 따로 'colloc'으로 모델에게 보여 준다
COLLOC = {
    "widely": "used adopted studied accepted applied recognized recognised known believed investigated",
    "well": "known established defined understood suited documented studied characterized characterised "
            "described posed separated",
    "closely": "related linked connected associated tied",
    "commonly": "used known observed employed adopted accepted assumed referred",
    "extensively": "studied used investigated explored discussed examined tested",
    "poorly": "understood known characterized characterised",
    "generally": "accepted believed assumed agreed considered",
    "recently": "proposed developed introduced reported shown observed discovered emerged",
    "previously": "reported proposed shown observed described published unknown",
    "increasingly": "used important popular common recognized recognised",
    "strongly": "correlated dependent influenced affected coupled related",
    "significantly": "improved reduced increased enhanced affected",
    "frequently": "used observed",
    "readily": "available obtained",
    "publicly": "available",
    "freely": "available",
    "fully": "understood",
    "directly": "related proportional",
    "inversely": "proportional related",
    "largely": "unknown unexplored",
    "computationally": "expensive efficient intensive",
    "highly": "dependent sensitive",
}
COLLOC = {a: set(v.split()) for a, v in COLLOC.items()}
UP_VERBS = {"set", "put", "sum", "end"}
UP_STEMS = {"set", "speed", "scal", "scale", "build", "buil", "pick", "show", "end", "sum", "break", "open", "follow",
            "back", "turn", "split", "spli", "mak", "tak", "keep", "trac", "trace", "convert", "feed", "bring", "brought"}
NOT_ADV = {"likely", "unlikely", "only", "early", "family", "apply", "supply", "reply", "rely", "fly", "july", "italy", "assembly",
           "anomaly", "monopoly", "poly", "belly", "jelly", "ally", "rally", "bully"}


def _general(abstract):
    """사전 없이 모양만 보고 뽑는 일반 패턴."""
    out = []

    def add(m, typ="general"):
        out.append({"text": m.group(0), "start": m.start(), "end": m.end(), "type": typ})

    # (1) 동사·분사(-ed/-ing/-s)나 형용사(-ive/-ent/-able ...) + 전치사. 'of'는 형용사형만 (명사+of는 너무 흔함)
    for m in re.finditer(B + r"([a-z]{3,})\s+(" + "|".join(GEN_PREPS.split()) + r")" + E, abstract):
        w, prep = m.group(1), m.group(2)
        if w in FUNCTION_WORDS or w in PREPS:
            continue
        verbish = w.endswith(("ed", "ing")) or w in IRREG_PP
        adjish = w.endswith(ADJ_SUFFIX)
        if prep == "of" and not adjish:
            continue
        # -s 동사 + 전치사 (relies on, belongs to). 명사 복수와 헷갈리기 쉬운 in/within/for/by/of는 뺀다
        s_verb = (w.endswith("s") and not w.endswith(("ss", "us", "is"))
                  and prep in ("to", "with", "from", "on", "into", "as", "upon"))
        if verbish or adjish or s_verb:
            add(m)
    # (2) be/been/being + (부사) + 과거분사 + 전치사
    for m in re.finditer(B + r"(?:be|been|being)\s+(?:[a-z]+ly\s+)?([a-z]+)\s+(?:" + "|".join(GEN_PREPS.split()) +
                         r")" + E, abstract):
        if m.group(1).endswith(("ed", "en", "wn")) or m.group(1) in IRREG_PP:
            add(m)
    # (3) It is + 형용사/분사 + that/to
    for m in re.finditer(B + r"[Ii]t\s+(?:is|was|has\s+been|remains|seems|becomes)\s+(?:not\s+|also\s+)?"
                         r"[a-z]+\s+(?:that|to|whether)" + E, abstract):
        add(m)
    # (4) 전치사 + 동명사: by using, without requiring, after applying
    for m in re.finditer(B + r"(?:by|without|after|before|upon|while|when|for|in|of|through|via)\s+([a-z]{3,}ing)" + E,
                         abstract):
        if m.group(1) not in NOT_ING:
            add(m)
    # (5) as + 과거분사 (+ by/in): as shown, as described in
    for m in re.finditer(B + r"[Aa]s\s+([a-z]+ed|shown|known|seen|given|found)(?:\s+(?:by|in|above|below))?" + E,
                         abstract):
        add(m)
    # (6) so ... that / too ... to / enough to
    for m in re.finditer(B + r"(?:so\s+[a-z]+\s+that|too\s+[a-z]+\s+to|[a-z]+\s+enough\s+to)" + E, abstract):
        add(m)
    # (7) 추상명사(-tion/-ment/-ence/-ity ...) + 전치사: dependence on, contribution to, reduction in
    for m in re.finditer(B + r"([a-z]{4,})\s+(of|to|in|on|for|between|with|from|into|over|among)" + E, abstract):
        if m.group(1).endswith(NOUN_SUFFIX):
            add(m, "noun_prep")
    # (8) -ly 부사 + 과거분사/형용사 (+ 전치사): widely used, closely related to, well known
    for m in re.finditer(B + r"([a-z]{3,}ly|well)\s+([a-z]{3,})(?:\s+(" + "|".join(GEN_PREPS.split()) + r"))?" + E,
                         abstract):
        adv, w = m.group(1), m.group(2)
        if adv in NOT_ADV or w in FUNCTION_WORDS or w in NOT_PP:
            continue
        if w.endswith(("ed", "en", "wn")) or w in IRREG_PP or w.endswith(ADJ_SUFFIX):
            add(m, "colloc" if w in COLLOC.get(adv, ()) else "adv_pp")
    # (9) there + be/exist: there is, there exists, there remains
    for m in re.finditer(B + r"[Tt]here\s+(?:is|are|was|were|exists?|existed|remains?|appears?\s+to\s+be|"
                         r"seems?\s+to\s+be|has\s+been|have\s+been)" + E, abstract):
        add(m, "exist")
    # (10) 현재완료(능동): has attracted, have received, has become (been은 수동 규칙이 맡는다)
    for m in re.finditer(B + r"(?:has|have|had)\s+(?:not\s+|also\s+|recently\s+|already\s+|long\s+)?"
                         r"([a-z]{3,})" + E, abstract):
        w = m.group(1)
        if w != "been" and w not in NOT_PP and (w.endswith(("ed", "en", "wn")) or w in IRREG_PP or w == "become"):
            add(m, "perfect")
    # (11) 동사 + 부사 불변화사: carried out, set up, broken down, turned off
    for m in re.finditer(B + r"([a-z]{3,})\s+(out|up|down|back|forward|away)" + E, abstract):
        w = m.group(1)
        if w in FUNCTION_WORDS or not (w.endswith(("ed", "ing")) or w in IRREG_PP or w in UP_VERBS):
            continue
        # up/back/away는 아무 동사 뒤에나 붙지 않는다 (sizes up, distances up 같은 오탐)
        if m.group(2) in ("up", "back", "away") and re.sub(r"(?:ted|ting|ped|ping|ed|ing|s)$", "", w) not in UP_STEMS:
            continue
        add(m, "phrasal")
    # (12) play a ... role in / one of the most
    for m in re.finditer(B + r"(?:play|plays|played|playing)\s+(?:a|an)\s+(?:[a-z]+\s+)?roles?\s+in" + E, abstract):
        add(m, "role")
    for m in re.finditer(B + r"[Oo]ne\s+of\s+the(?:\s+most)?" + E, abstract):
        add(m, "role")
    return out


def extract(abstract):
    """[{text, start, end, type, prio}] — 겹침 정리 전의 모든 후보."""
    global PATTERNS
    if PATTERNS is None:
        PATTERNS = _compile()
    out = []
    for typ, pat in PATTERNS:
        for m in pat.finditer(abstract):
            out.append({"text": m.group(0), "start": m.start(), "end": m.end(), "type": typ})

    # 수동태: 'be + 과거분사'만 남긴다
    keep = []
    for c in out:
        if c["type"] == "passive":
            last = c["text"].split()[-1]
            pp = c["text"].split()[-2] if last in PREPS or last == "using" else last
            if pp in NOT_PP or not (pp.endswith(("ed", "en", "wn")) or pp in IRREG_PP):
                continue
        keep.append(c)
    out = keep

    # 연결어: 문장 첫머리에서만 (뒤에 쉼표가 오거나 Here/In this paper 류)
    for m in re.finditer(B + "(?:" + alt(DISCOURSE_MULTI).replace(r"\ ", r"\s+") + "|" + alt(DISCOURSE) + ")" + E,
                         abstract):
        if _sentence_start(abstract, m.start()):
            nxt = abstract[m.end():m.end() + 1]
            if nxt == "," or m.group(0).startswith(("In this", "Here", "To this", "In ")):
                out.append({"text": m.group(0), "start": m.start(), "end": m.end(), "type": "discourse"})
    # 문장 첫머리의 -ly 부사 + 쉼표 (Interestingly, Remarkably, ...)
    for m in re.finditer(B + r"[A-Z][a-z]+ly(?=,)", abstract):
        if _sentence_start(abstract, m.start()):
            out.append({"text": m.group(0), "start": m.start(), "end": m.end(), "type": "discourse"})

    # 분사구문: ', leading to' / ', using' / 문장 첫머리 'Using'
    for m in re.finditer(r"(?<=,\s)([a-z]+ing)(\s+(?:that|to|in|on|from|with|for|of|as|by|into|at))?" + E, abstract):
        if _participle_ok(m.group(1)):
            out.append({"text": m.group(0), "start": m.start(), "end": m.end(), "type": "participle"})
    for m in re.finditer(B + r"([A-Z][a-z]+ing)(\s+(?:on|from|with|for|of|as|by|into|at|upon))?" + E, abstract):
        if _sentence_start(abstract, m.start()) and _participle_ok(m.group(1)):
            out.append({"text": m.group(0), "start": m.start(), "end": m.end(), "type": "participle"})

    # ---- 일반 규칙 (사전에 없는 것까지): 우선순위 4, 규칙 모드에서는 빈칸 채우기 정도로만 쓰이고
    #      LLM 모드에서 고를 거리를 늘리는 용도다.
    out += _general(abstract)

    # 수식 안 후보 제거
    math = _math_spans(abstract)
    out = [c for c in out if not any(s < c["end"] and c["start"] < e for s, e in math)]
    for c in out:
        c["prio"] = TYPE_PRIO[c["type"]]
    return out


def select(cands, k=10):
    """우선순위 → 위치 순으로 고르되, 글자 범위가 겹치거나 같은 문자열이면 건너뛴다.

    같은 위치에서 겹치면 더 긴 쪽(관계사 'in which' > 'which')을 먼저 본다.
    종류별 상한(TYPE_CAP)을 넘는 후보는 맨 뒤로 미룬다.
    """
    order = sorted(cands, key=lambda c: (c["prio"], c["start"], -(c["end"] - c["start"])))
    chosen, texts, deferred, per_type = [], set(), [], Counter()

    def fits(c):
        return c["text"].lower() not in texts and not any(
            c["start"] < o["end"] and o["start"] < c["end"] for o in chosen)

    for c in order:
        if not fits(c):
            continue
        if per_type[c["type"]] >= TYPE_CAP.get(c["type"], 99):
            deferred.append(c)
            continue
        chosen.append(c)
        texts.add(c["text"].lower())
        per_type[c["type"]] += 1
    for c in deferred:
        if fits(c):
            chosen.append(c)
            texts.add(c["text"].lower())
    return chosen if k is None else chosen[:k]


def ranked(abstract):
    """모델에게 보여 줄 후보 (빈칸 채우기 전용 종류는 뺀다)."""
    return select([c for c in extract(abstract) if c["type"] not in FILLER_TYPES], k=None)


def filler(abstract):
    """빈칸 채우기 전용 후보: 모델이 고른 것·다른 후보·이전 실행 표현을 다 쓰고도 10개가 안 될 때만 쓴다."""
    return select([c for c in extract(abstract) if c["type"] in FILLER_TYPES], k=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["example", "eval"], default="eval")
    ap.add_argument("--show", type=int, default=2, help="몇 편의 후보를 출력할지")
    args = ap.parse_args()
    papers = read_jsonl(EXAMPLE_PAPERS if args.split == "example" else EVAL_PAPERS)
    n_all, n_top, types, lens = [], [], Counter(), Counter()
    for i, p in enumerate(papers):
        r = ranked(p["abstract"])
        n_all.append(len(r))
        top = r[:10]
        n_top.append(len(top))
        types.update(c["type"] for c in top)
        lens.update(min(len(c["text"].split()), 5) for c in top)
        if i < args.show:
            print(f"\n[{p['paper_id']}] 후보 {len(r)}개")
            for c in r[:15]:
                print(f"  {c['prio']} {c['type']:10} {c['text']}")
    n = len(papers)
    print(f"\n논문 {n}편 · 후보 평균 {sum(n_all)/n:.1f}개 · 상위 10개 채운 평균 {sum(n_top)/n:.2f}개 · "
          f"10개 미만 {sum(x < 10 for x in n_top)}편 · 0개 {sum(x == 0 for x in n_top)}편")
    tot = sum(types.values())
    print("상위 10개의 종류:", ", ".join(f"{t} {v/tot:.0%}" for t, v in types.most_common()))
    print("단어 수:", ", ".join(f"{k}{'+' if k == 5 else ''}단어 {lens[k]/tot:.0%}" for k in sorted(lens)))


if __name__ == "__main__":
    main()
