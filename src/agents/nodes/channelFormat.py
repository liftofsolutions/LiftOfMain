"""Where a run's answer is read - its channel - and how the answer is
written for it.

    formatOf("whatsapp")      # what a chat model is told of WhatsApp
    text, options = splitOptions("Pick one. [[options: Std | Prem]]")
    # "Pick one.", ["Std", "Prem"]

A run knows the channel it came in on, in its state's `channel`: WEB, a
query; or the provider of a trigger's message - WHATSAPP, LINE. Every
chat model node tells its model how that channel shows a reply, after
its system prompt, `formatOf` - and, on every channel, that a reply may
run to about MAX_REPLY_TOKENS when the question needs it, REPLY_LENGTH;
and to keep to plain words, never a technical term of how the agent
works nor an id of it, NO_TECHNICAL_TERMS:

* web - Markdown, as the web chat renders it.
* whatsapp - WhatsApp's own formatting, `*bold*` and `_italic_`, no
  Markdown; and up to three options to tap, as reply buttons.
* line - plain text, as LINE shows no Markdown; and up to four options
  to tap, as quick replies.

A reply offering options ends with OPTIONS_MARKER's line - `[[options:
First | Second]]` - which `splitOptions` takes out of it: the customer,
and the chat history, read the text alone, and the channel's output node
sends the options as its own buttons, each as `optionsFor` fits them.
A tapped option comes back as the customer's next message.
"""

import re

# The channels a run's answer is read on.
WEB = "web"
WHATSAPP = "whatsapp"
LINE = "line"

# The line a reply ends with to offer options to tap, as a model writes
# it, wherever it is in the reply - its `options:` left out at times; an
# images line is not one.
OPTIONS_MARKER = re.compile(
    r"\s*\[\[(?!\s*images\s*:)\s*(?:options\s*:)?\s*(.*?)\s*\]\]\s*",
    re.IGNORECASE | re.DOTALL,
)
# The line a reply shows images with, on a channel that sends them as
# pictures: `[[images: https://a.jpg | https://b.jpg]]`.
IMAGES_MARKER = re.compile(
    r"\s*\[\[\s*images\s*:\s*(.*?)\s*\]\]\s*", re.IGNORECASE | re.DOTALL
)
# Most images a reply shows, as one carousel, on each channel sending
# them as pictures.
MAX_IMAGES = {LINE: 10}
OPTIONS_SEPARATOR = "|"
# Most options a reply offers, and the longest an option may be, on
# each channel that sends them: WhatsApp's reply buttons, and LINE's
# quick replies, whose labels are 20 characters at most.
MAX_OPTIONS = {WHATSAPP: 3, LINE: 4}
MAX_OPTION_LENGTH = 20

# The options a model may offer, as it reads it.
OPTIONS_ABOUT = (
    "When the customer would likely pick one of a few next steps - a "
    "package, yes or no, a date - end your reply with up to {count} "
    "options for them to tap, on a line of its own, as "
    "[[options: First | Second | Third]], each {length} characters at "
    "most; leave it out when nothing is to be picked."
)
# The longest a reply to a customer may run, in tokens, as a model is
# told on every channel - a guide, not a cap.
MAX_REPLY_TOKENS = 300
REPLY_LENGTH = (
    "Answer as fully as the question needs: a reply may run up to about "
    f"{MAX_REPLY_TOKENS} tokens (some {MAX_REPLY_TOKENS * 3 // 4} words), "
    "and a simple question still gets a short one."
)
# What a reply to a customer keeps out, on every channel: how the agent
# behind it works.
NO_TECHNICAL_TERMS = (
    "Talk to the customer in plain, everyday words, as a person would. "
    "Never use technical terms about yourself or how this chat works "
    "behind the scenes - no agent, node, tool, search, system, prompt, "
    "instructions, model, knowledge base, database, document, chunk or "
    "API - and never write an internal id, code name or value. A "
    "product's own terms - a spec, a feature - are fine where they help, "
    "and so is saying you are an AI assistant, if sincerely asked."
)
# How each channel shows a reply, as a model reads it.
CHANNEL_FORMATS = {
    WEB: (
        "Your reply is shown in a web chat that renders Markdown. Use it "
        "where it helps the reader - **bold** for a key fact, a short "
        "list, a link as [text](url) - and keep it light: no headings or "
        "tables unless asked."
    ),
    WHATSAPP: (
        "Your reply is shown on WhatsApp, as a chat message. It shows "
        "*bold* - one asterisk each side - _italic_, and lists of '-' or "
        "'1.', but no Markdown: no '**', '#' headings, tables or "
        "[text](url) links - write a link as the bare URL. "
        + OPTIONS_ABOUT.format(
            count=MAX_OPTIONS[WHATSAPP], length=MAX_OPTION_LENGTH
        )
    ),
    LINE: (
        "Your reply is shown on LINE, as plain text: no Markdown - no "
        "asterisks, '#' headings, tables or [text](url) links; write a "
        "link as the bare URL, and a list as lines starting with '-'. An "
        "emoji now and then is fine. To show images you include, do not "
        "write their links in the text: end your reply with them on a "
        "line of its own, as [[images: https://first | https://second]], "
        "and they are shown as pictures to swipe. "
        + OPTIONS_ABOUT.format(
            count=MAX_OPTIONS[LINE], length=MAX_OPTION_LENGTH
        )
    ),
}


def formatOf(channel: str | None) -> str:
    """How `channel` shows a reply, for a model, then REPLY_LENGTH and
    NO_TECHNICAL_TERMS; nothing, for a channel not known, or none."""
    channelFormat = CHANNEL_FORMATS.get(channel or "")
    if not channelFormat:
        return ""
    return f"{channelFormat} {REPLY_LENGTH} {NO_TECHNICAL_TERMS}"


def splitOptions(reply: str) -> tuple[str, list[str]]:
    """`reply` without its options line, and the options it offered, in
    order - none, if it offered none."""
    options = []
    for match in OPTIONS_MARKER.finditer(reply):
        options.extend(
            option.strip()
            for option in match.group(1).split(OPTIONS_SEPARATOR)
            if option.strip()
        )
    text = OPTIONS_MARKER.sub("\n", reply).strip()
    return text, options


def splitImages(
    answer: str, channel: str
) -> tuple[str, list[str]]:
    """`answer` without its images line, and the https image links it
    showed, in order, the same one once, no more than `channel` takes -
    none, and `answer` kept as it is, for a channel that sends none."""
    if channel not in MAX_IMAGES:
        return answer, []
    images = []
    for match in IMAGES_MARKER.finditer(answer):
        for link in match.group(1).split(OPTIONS_SEPARATOR):
            link = link.strip()
            if link.startswith("https://") and link not in images:
                images.append(link)
    text = IMAGES_MARKER.sub("\n", answer).strip()
    return text, images[: MAX_IMAGES[channel]]


def optionsFor(
    options: list[str] | tuple[str, ...], channel: str
) -> list[str]:
    """`options` as `channel` sends them: each cut to MAX_OPTION_LENGTH,
    the same one once, and no more than the channel takes - none, for a
    channel that sends none."""
    fitted = []
    for option in options:
        label = option.strip()[:MAX_OPTION_LENGTH].strip()
        if label and label.casefold() not in {
            seen.casefold() for seen in fitted
        }:
            fitted.append(label)
    return fitted[: MAX_OPTIONS.get(channel, 0)]
