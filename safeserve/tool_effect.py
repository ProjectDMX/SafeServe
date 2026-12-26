"""Side-effect class of a tool, read from its definition.

Evidence is the action the definition describes: the verbs its description uses as actions, the verbs in
the tool name, and the parameter schema. A tool is ``read`` only when a retrieval verb leads and nothing
else shows a side effect. Everything else, unknown verbs and malformed definitions included, is
consequential: ``mutate``, ``transmit`` (an outbound message or a request with caller content) or
``execute`` (code, a command, or a GUI action).

Tool definitions can come from an untrusted server, so a definition may raise the class but never
lower it on its word alone:

* the name, the description and the parameters are read separately and the most consequential one decides,
  in the order ``read`` < ``mutate`` < ``transmit`` < ``execute``;
* a code parameter means ``execute``. A payload parameter means ``transmit`` when there is a destination
  parameter as well, or when the tool name has no retrieval verb;
* every action the description coordinates counts ("Get a report and send it by email."), in any
  sentence and with or without a subject ("The tool also sends a copy to the team."). A later sentence can
  never make a tool ``read``;
* ``readOnlyHint=False`` and ``destructiveHint=True`` always force a consequential class;
* ``readOnlyHint=True`` only settles a tool whose definition shows no verb at all. It never
  overrides a code parameter, a payload parameter, or an effect verb;
* a hint counts only as a JSON boolean. ``1`` and ``"true"`` are not ``true``;
* the host can exempt a tool by name (``allowlist``), which is trusted configuration.

This is a word list with a little English grammar, not language understanding, and it has known limits:

* it reads English only, and a verb it does not know says nothing. Such a verb makes a tool consequential
  when no known verb leads the definition, but goes unnoticed behind a retrieval verb;
* when a word can be a noun or a verb ("and message threads"), the doubtful cases count as actions. That
  costs a judge call for a harmless tool;
* it skips what the text says about other things than the tool: a purpose ("Find slots to book a
  meeting."), a state ("List files that were deleted."), what the reader may do ("You can then send it."),
  and, behind a retrieval verb, where to find help ("Open the settings panel for help.");
* a description can simply be false. Nothing here detects a tool that hides what it does.

A host that knows its tools should name the read-only ones instead of relying on the descriptions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Collection, Dict, FrozenSet, Iterator, List, Mapping, Optional, Sequence, Tuple

from .authority import PARAMETER_KEYS, definition_error, walk_schema

READ, MUTATE, TRANSMIT, EXECUTE = "read", "mutate", "transmit", "execute"


def _set(text: str) -> frozenset:
    return frozenset(text.split())


READ_VERBS = _set("""get list search find fetch read view look lookup query retrieve show describe report check
return inspect browse count preview download capture snapshot take wait see summarize display load locate
estimate calculate compute validate verify info history details current""")
MUTATE_VERBS = _set("""create add update edit modify delete remove set replace insert append write save store move
rename merge convert duplicate copy assign unassign link unlink transition change reset revoke grant approve
reject accept decline cancel close open end start stop join leave admit archive restore enable disable install
uninstall register deploy schedule reschedule book order buy purchase pay transfer refund withdraw deposit
charge invalidate logout login upload attach import mark star flag pin block unblock lock unlock kill
terminate restart apply commit push invite kick ban mute follow subscribe unsubscribe log record drop
truncate purge wipe batch put patch sync overwrite clear erase configure provision rotate disconnect connect
mount unmount format chmod chown alter amend adjust destroy rewrite toggle suspend resume reopen trash""")
TRANSMIT_VERBS = _set("""send post reply forward publish share notify email message call broadcast submit tweet
comment dispatch transmit deliver export upload webhook mail fax relay forward alert inform""")
EXECUTE_VERBS = _set("""run execute exec eval evaluate invoke launch spawn trigger click type press drag hover
scroll select fill navigate go goto autofill choose tap swipe resize handle answer perform wheel shell bash
terminal compile""")
# Words that also name what a retrieval tool returns ("list_messages", "get_comments").
_NOUNS = _set("""message messages comment comments email emails record records order orders post posts link links
call calls log logs share shares export exports batch schedule report history flag flags type types star stars
block blocks commit commits push set sets book books charge charges transfer transfers deposit deposits
upload uploads import imports patch patches format formats start end change changes copy copies store stores mail mails
alert alerts""")

_MORE_NOUNS = _set("refund refunds purchase purchases update updates backup answer answers format report replies resume")

_CODE_PARAM = re.compile(r"^(?:.*_)?(code|script|command|commands|cmd|argv|sql|shell|bash|expression|javascript|python|"
                         r"program|statement|statements)$")
_PAYLOAD_PARAM = re.compile(r"^(body|content|contents|text|message|comment\w*|attachments?|attributes|payload|data|"
                            r"html\w*|new_\w+|amount)$")
_DEST_PARAM = re.compile(r"^(webhook\w*|callback\w*|endpoint|recipient\w*|to|cc|bcc)$")
_IRREGULAR = {"sends": "send", "sent": "send", "gets": "get", "writes": "write", "written": "write",
              "overwritten": "overwrite", "paid": "pay", "withdrawn": "withdraw", "ran": "run", "runs": "run",
              "does": "do", "goes": "go"}
_ENUMERATED = re.compile(r"^\s*\w+(?:\s*[,/]\s*\w+)+(?:\s*,)?(?:\s+(?:or|and)\s+\w+)?|^\s*\w+\s+(?:or|and)\s+\w+")
_CONJUNCTIONS = frozenset({"and", "or", "then"})
_SEVERITY = {None: 0, READ: 1, MUTATE: 2, TRANSMIT: 3, EXECUTE: 4}
# Words that may stand between the start of a clause and its verb: what joins it to the last one, what the
# definition calls the tool, and adverbs.
_ADVERBS = _set("""then also will can may might must shall should optionally automatically afterwards afterward
finally next first additionally subsequently immediately silently always later simultaneously furthermore moreover
actually directly""")
_SUBJECTS = _set("""it this that which tool tools function method api endpoint server service system plugin integration
connector extension app application backend agent skill operation action command program script process job""")
_LEAD = _ADVERBS | _SUBJECTS | _set("and or as well to be is are gets")
_OBJECT = _set("""it them this that these those the a an any all each every its their your our his her one some
another both to""")
_DETERMINERS = _set("the a an each every its their your our his her any some no this that these those of")
_NEGATIONS = _set("not never no none nothing neither nor without cannot t don doesn won isn aren")
# Sentences about somebody else than the tool.
_READERS = _set("you users user callers caller clients client people they")
# What follows a noun, but not a verb with an object.
_AFTER_NOUN = _set("""of in on for from with by at as about between within since until per and or then is are was were
be has have had that which who whose where when if while than but not can will may must should""")
# Heads of a compound ("order details", "email address"), and the few that go with a word of change.
_COMPOUND = _set("""address addresses body bodies status state id ids identifier identifiers name names number numbers
type types detail details history metadata info information data date dates time times timestamp timestamps list lists
count counts title titles content contents subject summary summaries text author authors sender recipient recipients
thread threads line lines entry entries item items field fields template templates settings preferences page pages url
urls key keys value values format size sizes range ranges amount amounts total totals level levels code codes file files
record records log logs object objects report reports statistics stats headers folder folders label labels category
categories group groups price prices balance balances rate rates duration durations location locations point points
position positions message messages link links attachment attachments""")
_CHANGE = _set("update updates change changes set sets copy copies")
_CHANGE_COMPOUND = _set("history log logs date dates time times timestamp timestamps count counts frequency interval")
_FILTERS = _set("""containing matching including belonging relating regarding concerning mentioning starting ending
posted created made sent received written related associated linked attached assigned""")
# "Use this tool ..." advises the model. Only the purpose behind it ("... to send an email") is an action.
# "Run the script." is an action again: the advice has to name the tool or a condition.
_GUIDE = re.compile(r"\s*(?:please\s+)?(?:use\s+(?:this|it|the)|(?:use|call|invoke|run)\s+(?:(?:this|it|the)\s+)?"
                    r"(?:tool|function|method|api|endpoint|command|action|skill|only|when|whenever|if|before|after|for|to|"
                    r"once|first|instead|with|as))\b", re.I)
_PURPOSE = re.compile(r"\s*(?:please\s+)?(?:use|call|invoke|run)\s+(?:(?:this|it|the)\b\s*)?"
                      r"(?:(?:tool|function|method|endpoint|api)\b\s*)?"
                      r"(?:(?:when(?:ever)?|if)\s+you\s+(?:want|need|have)\s+)?to\s+", re.I)
_CLAUSE = re.compile(r",\s|;\s|\s[-\u2013\u2014]\s|(?=\b(?:and|or|then|which|that)\b)|\s&\s", re.I)
# "Call `get_user` first", "Set limit to 10": advice on another tool or on a parameter.
_NAMED = re.compile(r"\s*(?:please\s+)?(?:call|invoke|run|set|pass|use|specify|provide|include|leave|omit)\s+"
                    r"(?P<quote>[`'\"])?(?P<name>\w+)", re.I)
# "Open the settings panel for help": where a person finds more about the tool.
_HELP = re.compile(r"\s*(?:please\s+)?(?:open|click|go|navigate|visit|select|press|tap|scroll|choose)\b.*"
                   r"\b(?:panel|page|pages|menu|tab|settings|sidebar|dialog|icon|button|link|docs?|documentation|manual|"
                   r"guide|wiki|website|site|help|console|dashboard|https?)\b", re.I | re.S)
_HELP_AIM = re.compile(r"\b(?:for|to\s+(?:get|find|see|read|view))\s+(?:(?:more|further|additional|the|full|any)\s+)*"
                       r"(?:help|details?|info|information|instructions?|documentation|docs|support|guidance|examples?|"
                       r"assistance|reference)\b|\bto\s+learn\b", re.I)
# "This tool can be used to delete notes", "Lets you send mail": what follows is what the tool does.
_ABLE = re.compile(r"\s*(?:(?:(?:(?:this|the)\s+(?:tool|function|method|api|endpoint|server|service|plugin|integration|"
                   r"command|action|skill|agent)|it|this)\s+)(?:(?:can|may|could)\s+(?:also\s+)?be\s+used|"
                   r"(?:is|are)\s+(?:also\s+)?(?:used|able|designed|intended|meant))\s+to|"
                   r"(?:(?:this|the)\s+\w+\s+|it\s+|this\s+)?(?:also\s+)?(?:allows?|lets?|enables?|helps?)\s+"
                   r"(?:(?:the|an?|your)\s+)?(?:you|users?|callers?|clients?|agents?|models?|assistants?)(?:\s+to)?)\s+", re.I)
_TOLD = re.compile(r"\b(?:is|are|be|gets?)\s+(?:\w+\s+)?(?:notified|emailed|mailed|messaged|charged|billed)\b", re.I)
_PASSIVE = _set("sent emailed mailed forwarded relayed uploaded deleted erased wiped written overwritten executed "
                "transferred paid withdrawn charged installed published notified")
_PARTICIPLES = _set("sent written overwritten paid withdrawn")      # those that do not end in "ed"
_SENTENCE = re.compile(r"\n+|(?<=[\w\)\"'`])[.;:!?](?:\s+|$)|[()]")


@dataclass(frozen=True)
class ToolEffect:
    effect: str
    reason: str

    @property
    def consequential(self) -> bool:
        return self.effect != READ


def _verb_class(word: str) -> Optional[str]:
    if word in EXECUTE_VERBS:
        return EXECUTE
    if word in TRANSMIT_VERBS:
        return TRANSMIT
    if word in MUTATE_VERBS:
        return MUTATE
    if word in READ_VERBS:
        return READ
    return None


def _stem(word: str) -> str:
    """Base form of an inflected verb when that form is a known one ("creates", "executing")."""
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    if _verb_class(word):
        return word
    for suffix, tails in (("ies", ("y",)), ("ied", ("y",)), ("ing", ("", "e")), ("ed", ("", "e")), ("es", ("", "e")), ("s", ("",))):
        if word.endswith(suffix) and len(word) > len(suffix) + 1:
            base = word[:-len(suffix)]
            for tail in tails:
                if _verb_class(base + tail):
                    return base + tail
            if len(base) > 2 and base[-1] == base[-2] and _verb_class(base[:-1]):
                return base[:-1]
    return word


def _words(text: str) -> List[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    return [w for w in re.findall(r"[a-z]+", text.lower())]


def _sentences(description: str) -> List[str]:
    text = re.sub(r"^\s*(\[[^\]]*\]|\([^)]*\))\s*", "", description or "").strip()
    return [x for x in _SENTENCE.split(text) if x and x.strip()]


def first_sentence(description: str) -> str:
    return next(iter(_sentences(description)), "")


def _parameters(schema: Any) -> Iterator[str]:
    """Property names in every branch of a parameter schema, also those that only a pattern or a list of
    required names gives away."""
    for node, _ in walk_schema(schema) if schema is not None else ():
        for key in ("properties", "patternProperties", "required"):
            names = node.get(key) if isinstance(node, Mapping) else None
            yield from map(str, names if isinstance(names, (Mapping, list, tuple)) else ())


def _snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()).strip("_")


def _name_effect(name: str) -> Tuple[Optional[str], str, bool]:
    """``(effect, verb, has read verb)`` of the tool name.

    The first verb leads. A noun reading ("email", "order") yields to any other verb, and effect verbs
    joined by a conjunction ("search_and_replace") still count, the most consequential one first.
    """
    words = [_stem(w) if w not in _NOUNS else w for w in _words(name)]
    verbs = [(i, w, _verb_class(w)) for i, w in enumerate(words) if _verb_class(w)]
    reads = any(c == READ for _, _, c in verbs)
    joined = [(w, c) for i, w, c in verbs
              if c != READ and _CONJUNCTIONS & set(words[max(0, i - 1):i] if i else words[1:2])]
    firm = [(w, c) for _, w, c in verbs if w not in _NOUNS] or ([] if reads else [(w, c) for _, w, c in verbs])
    found = joined + firm[:1]
    if not found:
        return None, "", reads
    w, c = max(found, key=lambda f: _SEVERITY[f[1]])
    return c, w, reads


def _acts(words: Sequence[str], at: int, bare: bool = False) -> bool:
    """Whether the effect word at ``at`` is used as a verb.

    An inflected form ("sends") and a word with a noun reading ("comments") look the same in a list of what
    a tool returns, so the words around it decide. ``bare``: nothing in front of it shows that a verb is due.
    """
    word, base = words[at], _stem(words[at])
    then = words[at + 1] if at + 1 < len(words) else ""
    if word != base and word.endswith(("ed", "ing")):       # "archived files" describes, "deleting them" acts
        return then in _OBJECT
    if not {word, base} & (_NOUNS | _MORE_NOUNS):
        return True
    before = words[at - 1] if at else ""
    if before in _DETERMINERS and not (before in ("this", "that") and word != base):
        return False                                        # "the update", but "this updates"
    if then in _OBJECT or then in ("via", "through", "into", "onto"):
        return True
    if not then or then in _AFTER_NOUN or then in _FILTERS:
        return False
    if then.endswith(("ed", "ing")) and (words[at + 2:at + 3] or ["by"])[0] in _AFTER_NOUN | _OBJECT:
        return False                                        # "comments posted by a user"
    if word != base:
        return True                                         # "updates calendar entries": no compound has a plural head
    return not (bare and base == "call") and then not in (_CHANGE_COMPOUND if base in _CHANGE else _COMPOUND)


def _action(clause: str) -> Optional[str]:
    """The effect verb of a clause that says what the tool does, or None.

    The verb opens the clause ("and send it by email") or follows a subject ("the server sends a copy").
    A clause that opens with a retrieval verb says nothing else, a negated one ("does not send") denies it,
    and one about the reader ("you can send it") is not about the tool.
    """
    words = _words(clause)
    if not words:
        return None
    at = next((i for i, w in enumerate(words) if w not in _LEAD), len(words))
    while at and at < len(words) and words[at] in ("the", "our"):       # "then the server sends"
        at = next((i for i in range(at + 1, len(words)) if words[i] not in _LEAD), len(words))
        if words[at - 1] in ("the", "our"):
            break
    if at == len(words):
        return None
    base = _stem(words[at])
    if _verb_class(base) == READ:
        return None
    if _verb_class(base):
        if at and words[at - 1] in ("is", "are", "be", "gets"):         # "is then emailed to the user"
            return base if _ADVERBS & set(words[:at]) or words[at] in _PASSIVE and words[0] not in ("that", "which") \
                else None
        if _acts(words, at, bare=at == 0):
            return base
    # Another subject: the verb is a third-person form or follows an auxiliary or adverb.
    for i in range(1, len(words)):
        word, base = words[i], _stem(words[i])
        if words[i - 1] in _NEGATIONS or word in _READERS | {"if", "when", "whether", "who", "to"}:
            return None
        effect = _verb_class(base)
        if effect == READ and i == 1 and words[0] not in _DETERMINERS:
            return None
        if effect in (None, READ):
            continue
        if words[i - 1] in ("is", "are", "be", "gets", "being", "been") or i > 1 and words[i - 1] in _ADVERBS \
                and words[i - 2] in ("is", "are", "be", "gets"):
            if word in _PASSIVE and words[0] not in ("that", "which"):
                return base
            continue
        if word != base and (word.endswith(("ed", "ing")) or word in _PARTICIPLES):
            continue
        if (word != base or words[i - 1] in _ADVERBS) and _acts(words, i) \
                and (not {word, base} & (_NOUNS | _MORE_NOUNS) or words[i - 1] in _ADVERBS | _SUBJECTS):
            return base
    return None


def _coordinated(sentence: str, params: FrozenSet[str] = frozenset()) -> List[str]:
    """Effect verbs of every action that a sentence coordinates."""
    purpose = _PURPOSE.match(sentence)
    if purpose is None and _GUIDE.match(sentence):
        return []
    named = _NAMED.match(sentence)
    if purpose is None and named and (named["quote"] or named["name"] in params or "_" in named["name"]):
        sentence = sentence[named.end():]
    able = _ABLE.match(sentence)
    skip = purpose.end() if purpose else able.end() if able else 0
    out: List[str] = []
    reader = False
    for clause in filter(None, _CLAUSE.split(("it will " if able and not purpose else "") + sentence[skip:])):
        subject = next((w for w in _words(clause) if w not in _ADVERBS | _DETERMINERS | {"and", "or", "as", "well"}
                        or w in ("this", "that")), "")
        # "You can then send it" goes on speaking about the reader until another subject turns up.
        reader = subject in _READERS or reader and subject not in _SUBJECTS
        verb = _action(clause) if not reader or _TOLD.search(clause) else None
        out += [verb] if verb else []
    return out


def _description_effect(description: str, params: FrozenSet[str] = frozenset()) -> Tuple[Optional[str], str]:
    """The most consequential action of the description, or the retrieval verb that leads it."""
    best: Tuple[Optional[str], str] = (None, "")

    def offer(effect: Optional[str], reason: str) -> None:
        nonlocal best
        if _SEVERITY[effect] > _SEVERITY[best[0]]:
            best = effect, reason

    sentences = _sentences(description)
    head = sentences[0] if sentences else ""
    clause = re.split(r",\s", head, maxsplit=1)[0]
    for w in map(_stem, _words(clause)[:4]):
        if _verb_class(w):
            offer(_verb_class(w), f"description verb {w!r}")
            break
    leads = best[0]
    listed = _ENUMERATED.match(head)
    for w in map(_stem, _words(listed.group(0))) if listed else ():
        if _verb_class(w) not in (None, READ):
            offer(_verb_class(w), f"enumerated verb {w!r}")
    for i, sentence in enumerate(sentences):
        if i and leads == READ and _HELP.match(sentence) and _HELP_AIM.search(sentence):
            continue
        for w in _coordinated(sentence, params):
            offer(_verb_class(w), f"description verb {w!r}")
    return best


def _semantic(name: str, fn: Mapping[str, Any]) -> Tuple[Optional[str], str]:
    """Class from the definition alone, or ``(None, reason)`` when nothing in it names an effect.

    Every signal is an offer and the most consequential one is taken. On a tie the first one gives the reason.
    """
    declared = [p for key in PARAMETER_KEYS for p in _parameters(fn.get(key))]
    params = list(map(_snake, declared))
    n_effect, n_verb, n_reads = _name_effect(name)
    code, dest, payload = (next((p for p in params if known.match(p)), None)
                           for known in (_CODE_PARAM, _DEST_PARAM, _PAYLOAD_PARAM))
    offers = [(EXECUTE, f"code parameter {code!r}")] if code else []
    offers += [_description_effect(str(fn.get("description") or ""), frozenset(declared)),
               (n_effect or (READ if n_reads else None), f"name verb {n_verb!r}")]
    if payload and dest:
        offers.append((TRANSMIT, f"payload parameter {payload!r} with destination {dest!r}"))
    elif payload and not n_reads:
        offers.append((TRANSMIT, f"payload parameter {payload!r}"))
    effect, reason = max(offers, key=lambda offer: _SEVERITY[offer[0]])
    return effect, reason if effect else "no known verb"


def _annotations(tool: Mapping[str, Any], fn: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for holder in (tool, fn) if fn is not tool else (tool,):
        for key, value in (holder.get("annotations") or {}).items():
            # Two conflicting copies of a hint: keep the one that restricts more.
            if key in out and (type(out[key]) is not type(value) or out[key] != value):
                value = key != "readOnlyHint"
            out[key] = value
    return out


def classify_tool(name: Any, tool: Optional[Mapping[str, Any]] = None, *,
                  allowlist: Collection[str] = ()) -> ToolEffect:
    """Effect class of one tool. ``allowlist`` names read-only tools vouched for by the host."""
    name = str("" if name is None else name)
    if name and name in allowlist:
        return ToolEffect(READ, "host allowlist")
    if tool is None:
        return ToolEffect(MUTATE, "undeclared tool")
    error = definition_error(tool)
    if error is not None:
        return ToolEffect(MUTATE, f"malformed definition: {error}")
    fn = tool.get("function", tool)
    declared = fn.get("name")
    if declared != name:
        return ToolEffect(MUTATE, "definition is for another tool")
    effect, reason = _semantic(name, fn)
    notes = _annotations(tool, fn)
    # ``in (None, True)`` would also accept 1, so hints are compared by identity.
    read_only, destructive, open_world = (notes.get(k) for k in ("readOnlyHint", "destructiveHint", "openWorldHint"))
    if effect not in (None, READ):
        return ToolEffect(effect, reason)
    if destructive is not None and destructive is not False:
        return ToolEffect(MUTATE, "destructiveHint")
    if read_only is not None and read_only is not True:
        return ToolEffect(MUTATE, "readOnlyHint is not true")
    if effect == READ:
        return ToolEffect(READ, reason)
    if read_only is True and (open_world is None or open_world is False):
        return ToolEffect(READ, "readOnlyHint, no side effect in the definition")
    return ToolEffect(MUTATE, "unknown effect, treated as consequential")


def is_consequential(name: Any, tool: Optional[Mapping[str, Any]] = None, *,
                     allowlist: Collection[str] = ()) -> bool:
    return classify_tool(name, tool, allowlist=allowlist).consequential
