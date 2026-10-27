/*!
 * ragChat - a small chat widget for a rag agent.
 *
 * One line adds it to a page:
 *
 *   <script src="ragChat.js" data-api-url="https://api.example.com"
 *     data-project-id="PROJECT_ID" data-agent-id="AGENT_ID"></script>
 *
 * or, for full control, load the file and call RagChat.init({...}).
 *
 * The widget talks to POST /agents/{projectId}/{agentId}/query. Sending,
 * receiving and waiting are kept inside this closure: a page gets only
 * open, close, toggle, clear and destroy.
 */
(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.RagChat = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function (win) {
  "use strict";

  const VERSION = "0.1.0";
  // A browser keeps about 4KB per cookie; the saved chat is trimmed,
  // oldest message first, to stay under this.
  const MAX_COOKIE_BYTES = 3800;
  const MAX_INPUT_HEIGHT = 120;
  const UUID_PATTERN =
    /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  const POSITIONS = ["bottom-right", "bottom-left", "top-right", "top-left"];
  const ANIMATIONS = ["slide", "fade", "scale", "none"];

  const DEFAULT_THEME = {
    primary: "#4f46e5",
    primaryText: "#ffffff",
    headerBackground: "",
    background: "#ffffff",
    text: "#1f2937",
    mutedText: "#6b7280",
    userBubble: "#4f46e5",
    userText: "#ffffff",
    botBubble: "#f3f4f6",
    botText: "#1f2937",
    errorBubble: "#fef2f2",
    errorText: "#b91c1c",
    border: "#e5e7eb",
    radius: "16px",
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif",
    shadow: "0 12px 40px rgba(0, 0, 0, 0.18)",
  };

  const DEFAULTS = {
    apiUrl: "",
    projectId: "",
    agentId: "",
    position: "bottom-right",
    offsetX: 20,
    offsetY: 20,
    zIndex: 2147483000,
    launcherSize: 56,
    launcherIcon: "",
    width: 360,
    height: 520,
    animation: "slide",
    animationDuration: 250,
    title: "Chat with us",
    subtitle: "",
    greeting: "Hi! How can I help you?",
    placeholder: "Type a message...",
    errorMessage: "Sorry, something went wrong. Please try again.",
    timeoutMs: 60000,
    rateLimit: 10,
    rateWindowMs: 60000,
    rateLimitMessage:
      "You are sending messages too quickly. Please wait {seconds}s.",
    openOnLoad: false,
    saveChat: true,
    cookieName: "",
    cookieDays: 7,
    maxSavedMessages: 30,
    customCss: "",
    theme: DEFAULT_THEME,
  };

  const ICON_CHAT =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
    '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 ' +
    '2 2z"/></svg>';
  const ICON_CLOSE =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 ' +
    '12"/></svg>';
  const ICON_SEND =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
    '<path d="M22 2 11 13M22 2l-7 20-4-9-9-4z"/></svg>';
  const ICON_NEW =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
    '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>';

  function px(value) {
    return typeof value === "number" ? value + "px" : String(value);
  }

  function mergeOptions(options) {
    const merged = Object.assign({}, DEFAULTS, options);
    merged.theme = Object.assign({}, DEFAULT_THEME, options.theme);
    if (!POSITIONS.includes(merged.position)) {
      merged.position = DEFAULTS.position;
    }
    if (!ANIMATIONS.includes(merged.animation)) {
      merged.animation = DEFAULTS.animation;
    }
    return merged;
  }

  function coerce(sample, value) {
    if (typeof sample === "number") return Number(value);
    if (typeof sample === "boolean") return value !== "false";
    return value;
  }

  // data-agent-id -> agentId, data-theme-primary -> theme.primary.
  function readScriptOptions(script) {
    const options = { theme: {} };
    Object.keys(script.dataset).forEach(function (key) {
      const value = script.dataset[key];
      if (key.startsWith("theme") && key.length > 5) {
        const themeKey = key.charAt(5).toLowerCase() + key.slice(6);
        if (themeKey in DEFAULT_THEME) options.theme[themeKey] = value;
      } else if (key in DEFAULTS && key !== "theme") {
        options[key] = coerce(DEFAULTS[key], value);
      }
    });
    return options;
  }

  function newConvoId() {
    const cryptoApi = win.crypto;
    if (cryptoApi && cryptoApi.randomUUID) return cryptoApi.randomUUID();
    const bytes = new Uint8Array(16);
    cryptoApi.getRandomValues(bytes);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, function (byte) {
      return byte.toString(16).padStart(2, "0");
    }).join("");
    return [
      hex.slice(0, 8),
      hex.slice(8, 12),
      hex.slice(12, 16),
      hex.slice(16, 20),
      hex.slice(20),
    ].join("-");
  }

  function readCookie(name) {
    const cookies = win.document.cookie ? win.document.cookie.split("; ") : [];
    for (const cookie of cookies) {
      const split = cookie.indexOf("=");
      if (cookie.slice(0, split) === name) {
        return decodeURIComponent(cookie.slice(split + 1));
      }
    }
    return null;
  }

  function writeCookie(name, encodedValue, maxAgeSeconds) {
    const secure = win.location.protocol === "https:" ? "; Secure" : "";
    win.document.cookie =
      name + "=" + encodedValue + "; max-age=" + maxAgeSeconds +
      "; path=/; SameSite=Lax" + secure;
  }

  // The chat as a cookie value: the newest messages that fit.
  function serializeChat(convoId, messages, maxMessages) {
    const kept = (maxMessages > 0 ? messages.slice(-maxMessages) : []).map(
      function (message) {
        return [message.role === "user" ? "u" : "b", message.text];
      }
    );
    let value = encodeURIComponent(JSON.stringify({ c: convoId, m: kept }));
    while (value.length > MAX_COOKIE_BYTES && kept.length) {
      kept.shift();
      value = encodeURIComponent(JSON.stringify({ c: convoId, m: kept }));
    }
    return value;
  }

  function loadChat(name) {
    try {
      const saved = JSON.parse(readCookie(name));
      if (!saved || !UUID_PATTERN.test(saved.c)) return null;
      const messages = (Array.isArray(saved.m) ? saved.m : [])
        .filter(function (entry) {
          return Array.isArray(entry) && typeof entry[1] === "string";
        })
        .map(function (entry) {
          return { role: entry[0] === "u" ? "user" : "bot", text: entry[1] };
        });
      return { convoId: saved.c, messages: messages };
    } catch (error) {
      return null;
    }
  }

  function buildCss(options) {
    const theme = options.theme;
    const vertical = options.position.startsWith("top") ? "top" : "bottom";
    const horizontal = options.position.endsWith("left") ? "left" : "right";
    const launcherSize = px(options.launcherSize);
    const offsetX = px(options.offsetX);
    const offsetY = px(options.offsetY);
    const duration =
      options.animation === "none" ? "0ms" : options.animationDuration + "ms";
    const slideDistance = vertical === "bottom" ? "16px" : "-16px";
    const closedTransform = {
      slide: "translateY(" + slideDistance + ")",
      scale: "scale(0.85)",
      fade: "none",
      none: "none",
    }[options.animation];

    return `
      :host { all: initial; }
      *, *::before, *::after { box-sizing: border-box; }
      .root {
        --rc-primary: ${theme.primary};
        --rc-primary-text: ${theme.primaryText};
        --rc-header: ${theme.headerBackground || theme.primary};
        --rc-background: ${theme.background};
        --rc-text: ${theme.text};
        --rc-muted: ${theme.mutedText};
        --rc-user-bubble: ${theme.userBubble};
        --rc-user-text: ${theme.userText};
        --rc-bot-bubble: ${theme.botBubble};
        --rc-bot-text: ${theme.botText};
        --rc-error-bubble: ${theme.errorBubble};
        --rc-error-text: ${theme.errorText};
        --rc-border: ${theme.border};
        --rc-radius: ${theme.radius};
        --rc-shadow: ${theme.shadow};
        position: fixed;
        ${vertical}: ${offsetY};
        ${horizontal}: ${offsetX};
        z-index: ${options.zIndex};
        font-family: ${theme.fontFamily};
        font-size: 14px;
        line-height: 1.45;
        color: var(--rc-text);
      }
      button { font: inherit; }
      .launcher {
        width: ${launcherSize};
        height: ${launcherSize};
        padding: 0;
        border: none;
        border-radius: 50%;
        cursor: pointer;
        display: flex;
        align-items: center;
        justify-content: center;
        background: var(--rc-primary);
        color: var(--rc-primary-text);
        box-shadow: var(--rc-shadow);
        transition: transform 0.2s;
      }
      .launcher:hover { transform: scale(1.06); }
      .launcher svg { width: 50%; height: 50%; }
      .launcher img { width: 60%; height: 60%; object-fit: contain; }
      .launcher .iconClose, .open .launcher .iconOpen { display: none; }
      .open .launcher .iconClose { display: block; }
      .panel {
        position: absolute;
        ${vertical}: calc(${launcherSize} + 12px);
        ${horizontal}: 0;
        width: ${px(options.width)};
        height: ${px(options.height)};
        max-width: calc(100vw - 2 * ${offsetX});
        max-height: calc(100vh - ${launcherSize} - 12px - 2 * ${offsetY});
        display: flex;
        flex-direction: column;
        overflow: hidden;
        background: var(--rc-background);
        border: 1px solid var(--rc-border);
        border-radius: var(--rc-radius);
        box-shadow: var(--rc-shadow);
        opacity: 0;
        visibility: hidden;
        pointer-events: none;
        transform: ${closedTransform};
        transform-origin: ${vertical} ${horizontal};
        transition: opacity ${duration}, transform ${duration},
          visibility 0s linear ${duration};
      }
      .open .panel {
        opacity: 1;
        visibility: visible;
        pointer-events: auto;
        transform: none;
        transition: opacity ${duration}, transform ${duration},
          visibility 0s;
      }
      .header {
        display: flex;
        align-items: center;
        gap: 4px;
        padding: 14px 12px 14px 16px;
        background: var(--rc-header);
        color: var(--rc-primary-text);
      }
      .titles { flex: 1; min-width: 0; }
      .title { font-size: 15px; font-weight: 600; }
      .subtitle { font-size: 12px; opacity: 0.85; }
      .subtitle:empty { display: none; }
      .iconButton {
        display: flex;
        padding: 6px;
        border: none;
        border-radius: 8px;
        cursor: pointer;
        background: transparent;
        color: inherit;
      }
      .iconButton:hover { background: rgba(255, 255, 255, 0.18); }
      .iconButton svg { width: 18px; height: 18px; }
      .messages {
        flex: 1;
        display: flex;
        flex-direction: column;
        gap: 8px;
        padding: 16px;
        overflow-y: auto;
      }
      .message {
        max-width: 80%;
        padding: 9px 13px;
        border-radius: 14px;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
      }
      .bot, .error, .typing {
        align-self: flex-start;
        border-bottom-left-radius: 4px;
      }
      .bot, .typing {
        background: var(--rc-bot-bubble);
        color: var(--rc-bot-text);
      }
      .error {
        background: var(--rc-error-bubble);
        color: var(--rc-error-text);
      }
      .user {
        align-self: flex-end;
        border-bottom-right-radius: 4px;
        background: var(--rc-user-bubble);
        color: var(--rc-user-text);
      }
      .typing { display: flex; gap: 4px; padding: 13px; }
      .typing span {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--rc-muted);
        animation: rcBounce 1.2s infinite both;
      }
      .typing span:nth-child(2) { animation-delay: 0.2s; }
      .typing span:nth-child(3) { animation-delay: 0.4s; }
      @keyframes rcBounce {
        0%, 80%, 100% { opacity: 0.3; transform: translateY(0); }
        40% { opacity: 1; transform: translateY(-3px); }
      }
      .composer {
        display: flex;
        align-items: flex-end;
        gap: 8px;
        padding: 10px;
        border-top: 1px solid var(--rc-border);
      }
      .input {
        flex: 1;
        min-height: 40px;
        max-height: ${MAX_INPUT_HEIGHT}px;
        padding: 9px 12px;
        resize: none;
        outline: none;
        border: 1px solid var(--rc-border);
        border-radius: 12px;
        background: transparent;
        color: inherit;
        font: inherit;
      }
      .input:focus { border-color: var(--rc-primary); }
      .input::placeholder { color: var(--rc-muted); }
      .send {
        flex-shrink: 0;
        width: 40px;
        height: 40px;
        display: flex;
        align-items: center;
        justify-content: center;
        border: none;
        border-radius: 50%;
        cursor: pointer;
        background: var(--rc-primary);
        color: var(--rc-primary-text);
      }
      .send:disabled { opacity: 0.5; cursor: default; }
      .send svg { width: 18px; height: 18px; }
      @media (max-width: 480px) {
        .panel {
          position: fixed;
          inset: 0;
          width: 100%;
          height: 100%;
          max-width: none;
          max-height: none;
          border: none;
          border-radius: 0;
        }
        .open .launcher { display: none; }
      }
      @media (prefers-reduced-motion: reduce) {
        .panel, .open .panel, .launcher { transition: none; }
      }
      ${options.customCss}
    `;
  }

  function element(tag, className, part) {
    const node = win.document.createElement(tag);
    if (className) node.className = className;
    if (part) node.setAttribute("part", part);
    return node;
  }

  function iconButton(className, label, icon) {
    const button = element("button", className);
    button.type = "button";
    button.setAttribute("aria-label", label);
    button.title = label;
    button.innerHTML = icon;
    return button;
  }

  function createWidget(options) {
    const doc = win.document;
    const cookieName = options.cookieName || "ragChat_" + options.agentId;
    const queryUrl =
      options.apiUrl.replace(/\/+$/, "") +
      "/agents/" + encodeURIComponent(options.projectId) +
      "/" + encodeURIComponent(options.agentId) + "/query";
    const saved = options.saveChat ? loadChat(cookieName) : null;
    const state = {
      convoId: saved ? saved.convoId : newConvoId(),
      messages: saved ? saved.messages : [],
      waiting: false,
      isOpen: false,
      sentTimes: [],
      rateNotice: null,
    };

    const host = element("div", "rag-chat");
    // Closed, so page scripts cannot reach in; ::part still styles it.
    const shadow = host.attachShadow({ mode: "closed" });
    const style = element("style");
    style.textContent = buildCss(options);

    const rootNode = element("div", "root", "root");
    const panel = element("div", "panel", "panel");
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-label", options.title);

    const header = element("div", "header", "header");
    const titles = element("div", "titles");
    const title = element("div", "title", "title");
    title.textContent = options.title;
    const subtitle = element("div", "subtitle", "subtitle");
    subtitle.textContent = options.subtitle;
    titles.append(title, subtitle);
    const newChatButton = iconButton("iconButton", "New chat", ICON_NEW);
    const closeButton = iconButton("iconButton", "Close chat", ICON_CLOSE);
    header.append(titles, newChatButton, closeButton);

    const messageList = element("div", "messages", "messages");
    messageList.setAttribute("aria-live", "polite");
    const typing = element("div", "message typing", "typing");
    typing.setAttribute("aria-label", "Waiting for a reply");
    typing.append(element("span"), element("span"), element("span"));

    const composer = element("form", "composer", "composer");
    const input = element("textarea", "input", "input");
    input.rows = 1;
    input.placeholder = options.placeholder;
    input.setAttribute("aria-label", options.placeholder);
    const sendButton = iconButton("send", "Send", ICON_SEND);
    sendButton.type = "submit";
    sendButton.setAttribute("part", "send");
    composer.append(input, sendButton);

    panel.append(header, messageList, composer);

    const launcher = element("button", "launcher", "launcher");
    launcher.type = "button";
    launcher.setAttribute("aria-label", "Open chat");
    launcher.setAttribute("aria-expanded", "false");
    if (options.launcherIcon) {
      const image = element("img", "iconOpen");
      image.src = options.launcherIcon;
      image.alt = "";
      launcher.append(image);
    } else {
      launcher.insertAdjacentHTML(
        "beforeend", ICON_CHAT.replace("<svg", '<svg class="iconOpen"')
      );
    }
    launcher.insertAdjacentHTML(
      "beforeend", ICON_CLOSE.replace("<svg", '<svg class="iconClose"')
    );

    rootNode.append(panel, launcher);
    shadow.append(style, rootNode);

    function scrollToEnd() {
      messageList.scrollTop = messageList.scrollHeight;
    }

    function addBubble(kind, text) {
      const bubble = element("div", "message " + kind, "message " + kind);
      bubble.textContent = text;
      messageList.append(bubble);
      scrollToEnd();
      return bubble;
    }

    // Milliseconds until another message may be sent, or 0 after taking
    // a slot: at most rateLimit messages in any rateWindowMs.
    function takeRateSlot() {
      if (options.rateLimit <= 0) return 0;
      const now = Date.now();
      const sentTimes = state.sentTimes;
      while (sentTimes.length && now - sentTimes[0] >= options.rateWindowMs) {
        sentTimes.shift();
      }
      if (sentTimes.length < options.rateLimit) {
        sentTimes.push(now);
        return 0;
      }
      return options.rateWindowMs - (now - sentTimes[0]);
    }

    // One notice at a time, however often send is pressed.
    function showRateNotice(waitMs) {
      if (state.rateNotice) state.rateNotice.remove();
      state.rateNotice = addBubble(
        "error",
        options.rateLimitMessage.replace(
          "{seconds}", String(Math.ceil(waitMs / 1000))
        )
      );
    }

    function renderChat() {
      messageList.textContent = "";
      if (options.greeting) addBubble("bot", options.greeting);
      state.messages.forEach(function (message) {
        addBubble(message.role, message.text);
      });
    }

    function saveChat() {
      if (!options.saveChat) return;
      writeCookie(
        cookieName,
        serializeChat(
          state.convoId, state.messages, options.maxSavedMessages
        ),
        options.cookieDays * 86400
      );
    }

    function pushMessage(role, text) {
      state.messages.push({ role: role, text: text });
      addBubble(role, text);
      saveChat();
    }

    function setWaiting(waiting) {
      state.waiting = waiting;
      sendButton.disabled = waiting;
      if (waiting) {
        messageList.append(typing);
        scrollToEnd();
      } else {
        typing.remove();
      }
    }

    async function queryAgent(message) {
      const controller = new AbortController();
      const timer = setTimeout(function () {
        controller.abort();
      }, options.timeoutMs);
      try {
        const response = await fetch(queryUrl, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: message, convoId: state.convoId }),
          signal: controller.signal,
        });
        const body = await response.json();
        if (!response.ok || typeof body.answer !== "string") {
          throw new Error(body.error || "HTTP " + response.status);
        }
        return body.answer;
      } finally {
        clearTimeout(timer);
      }
    }

    async function sendMessage() {
      const text = input.value.trim();
      if (!text || state.waiting) return;
      const waitMs = takeRateSlot();
      if (waitMs > 0) {
        showRateNotice(waitMs);
        return;
      }
      if (state.rateNotice) {
        state.rateNotice.remove();
        state.rateNotice = null;
      }
      const convoId = state.convoId;
      input.value = "";
      growInput();
      pushMessage("user", text);
      setWaiting(true);
      let answer = null;
      try {
        answer = await queryAgent(text);
      } catch (error) {
        console.warn("RagChat: the query failed.", error);
      }
      // A new chat was started while this one waited: drop its reply.
      if (state.convoId !== convoId) return;
      setWaiting(false);
      if (answer === null) {
        addBubble("error", options.errorMessage);
      } else {
        pushMessage("bot", answer);
      }
    }

    function growInput() {
      input.style.height = "auto";
      input.style.height =
        Math.min(input.scrollHeight, MAX_INPUT_HEIGHT) + "px";
    }

    function open() {
      state.isOpen = true;
      rootNode.classList.add("open");
      launcher.setAttribute("aria-expanded", "true");
      launcher.setAttribute("aria-label", "Close chat");
      scrollToEnd();
      input.focus({ preventScroll: true });
    }

    function close() {
      state.isOpen = false;
      rootNode.classList.remove("open");
      launcher.setAttribute("aria-expanded", "false");
      launcher.setAttribute("aria-label", "Open chat");
    }

    function toggle() {
      if (state.isOpen) close();
      else open();
    }

    function clear() {
      state.convoId = newConvoId();
      state.messages = [];
      setWaiting(false);
      if (options.saveChat) writeCookie(cookieName, "", 0);
      renderChat();
    }

    function destroy() {
      host.remove();
    }

    launcher.addEventListener("click", toggle);
    closeButton.addEventListener("click", close);
    newChatButton.addEventListener("click", clear);
    composer.addEventListener("submit", function (event) {
      event.preventDefault();
      sendMessage();
    });
    input.addEventListener("input", growInput);
    input.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        sendMessage();
      }
    });
    rootNode.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && state.isOpen) close();
    });

    renderChat();
    doc.body.append(host);
    if (options.openOnLoad) open();

    return Object.freeze({
      open: open,
      close: close,
      toggle: toggle,
      clear: clear,
      destroy: destroy,
      isOpen: function () {
        return state.isOpen;
      },
    });
  }

  function init(options) {
    const merged = mergeOptions(options || {});
    if (!merged.projectId || !merged.agentId) {
      throw new Error("RagChat: projectId and agentId are required.");
    }
    return createWidget(merged);
  }

  // A script tag carrying data-agent-id starts the widget on its own.
  const script = win.document && win.document.currentScript;
  if (script && script.dataset.agentId) {
    const start = function () {
      init(readScriptOptions(script));
    };
    if (win.document.readyState === "loading") {
      win.document.addEventListener("DOMContentLoaded", start);
    } else {
      start();
    }
  }

  return Object.freeze({ init: init, version: VERSION });
});
