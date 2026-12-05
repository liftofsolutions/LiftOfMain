# ragChat

A small chat widget (one file, no dependencies, no build step) that puts a
rag agent on any website. It talks to:

```
POST {apiUrl}/agents/{projectId}/{agentId}/query
     { "message": "...", "convoId": "<uuid>" }  ->  { "answer": "..." }
```

The widget handles sending, receiving, the waiting indicator, timeouts,
errors and the conversation id itself. None of that is exposed to the page.

## Add it in one line

```html
<script src="ragChat.js" data-api-url="https://api.example.com"
  data-project-id="PROJECT_ID" data-agent-id="AGENT_ID"></script>
```

Any option below can be given as a `data-` attribute, in kebab-case
(`data-open-on-load="true"`). Theme keys take a `theme-` prefix
(`data-theme-primary="#0f766e"`).

## Or start it from code

```html
<script src="ragChat.js"></script>
<script>
  const chat = RagChat.init({
    apiUrl: "https://api.example.com",
    projectId: "PROJECT_ID",
    agentId: "AGENT_ID",
    position: "bottom-left",
    animation: "scale",
    theme: { primary: "#0f766e", background: "linear-gradient(#fff, #f0fdfa)" },
  });

  chat.open();      // also: close(), toggle(), clear(), destroy(), isOpen()
</script>
```

## Options

| Option              | Default                 | What it does                                  |
| ------------------- | ----------------------- | --------------------------------------------- |
| `apiUrl`            | `""` (same origin)      | Base URL of the API.                          |
| `projectId`         | required                | The agent's project.                          |
| `agentId`           | required                | The agent to ask.                             |
| `position`          | `"bottom-right"`        | `bottom-right`, `bottom-left`, `top-right`, `top-left`. |
| `offsetX`/`offsetY` | `20`                    | Distance from the screen edges (px or CSS).   |
| `zIndex`            | `2147483000`            | Stacking order.                               |
| `launcherSize`      | `56`                    | Icon button size.                             |
| `launcherIcon`      | built-in icon           | Image URL for the icon button.                |
| `width`/`height`    | `360` / `520`           | Size of the expanded panel.                   |
| `animation`         | `"slide"`               | `slide`, `fade`, `scale` or `none`.           |
| `animationDuration` | `250`                   | Milliseconds.                                 |
| `title`/`subtitle`  | `"Chat with us"` / `""` | Header text.                                  |
| `greeting`          | `"Hi! How can I help you?"` | First bot bubble; `""` for none.          |
| `placeholder`       | `"Type a message..."`   | Input placeholder.                            |
| `errorMessage`      | a generic apology       | Shown when a query fails or times out.        |
| `timeoutMs`         | `60000`                 | How long to wait for an answer.               |
| `rateLimit`         | `10`                    | Messages allowed per window; `0` turns it off. |
| `rateWindowMs`      | `60000`                 | Length of the sliding window.                 |
| `rateLimitMessage`  | "...wait {seconds}s."   | Shown when the limit is hit.                  |
| `openOnLoad`        | `false`                 | Open the panel straight away.                 |
| `saveChat`          | `true`                  | Keep the chat in a cookie across page loads.  |
| `cookieName`        | `ragChat_<agentId>`     | Cookie the chat is saved in.                  |
| `cookieDays`        | `7`                     | How long the cookie lives.                    |
| `maxSavedMessages`  | `30`                    | Newest messages kept in the cookie.           |
| `customCss`         | `""`                    | Extra CSS added inside the widget.            |
| `theme`             | see below               | Colors, fonts, radius, shadow.                |

`theme` keys: `primary`, `primaryText`, `headerBackground`, `background`,
`text`, `mutedText`, `userBubble`, `userText`, `botBubble`, `botText`,
`errorBubble`, `errorText`, `border`, `radius`, `fontFamily`, `shadow`.
Every value is plain CSS, so `background` and `headerBackground` can be
gradients or images.

## Styling further

The widget renders in a closed shadow root, so the page's CSS cannot break
it. To restyle a part, use `customCss` (classes: `.launcher`, `.panel`,
`.header`, `.messages`, `.message.user`, `.message.bot`, `.typing`,
`.composer`, `.input`, `.send`), or `::part` from the page:

```css
.rag-chat::part(launcher) { border-radius: 12px; }
.rag-chat::part(panel) { backdrop-filter: blur(8px); }
```

## Saved chats

The chat and its `convoId` are saved in one cookie, so a visitor who
reloads goes on with the same conversation. A cookie holds about 4KB, so
the oldest messages are dropped to make it fit. The server keeps the full
history under the `convoId` regardless. "New chat" in the header starts a
fresh conversation and clears the cookie.

## Server requirement

When the widget runs on a different origin than the API, the API has to
allow that origin through CORS.
