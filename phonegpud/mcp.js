#!/usr/bin/env node
// MCP server (stdio) that lets Claude Code use the AI model running on the iPhone.
//
//   claude mcp add --scope user phone-ai -- node "<this folder>\phonegpud\mcp.js"
//
// Tools: phone_ai_ask (send a prompt to the phone's model) and phone_ai_status. The PhoneGPU app
// must be on, with the phone connected; requests go to its local API at 127.0.0.1:8765.

import { createInterface } from 'node:readline';

const API = process.env.PHONEGPU_API || 'http://127.0.0.1:8765';

const TOOLS = [
  {
    name: 'phone_ai_ask',
    description: 'Ask the small AI model running on the user\'s iPhone GPU (through PhoneGPU) and get its answer. ' +
      'Good for quick drafts, rewording, summaries of short text, or anything the user wants done on-device. ' +
      'It is a small model (1-3B parameters, about 4k tokens of context): keep prompts short and self-contained.',
    inputSchema: {
      type: 'object',
      properties: {
        prompt: { type: 'string', description: 'What to ask the phone model.' },
        system: { type: 'string', description: 'Optional instructions for the phone model.' },
        max_tokens: { type: 'number', description: 'Longest answer, in tokens (default 512, at most 1024).' },
        model: { type: 'string', description: 'Optional model id; by default the one loaded on the phone.' },
      },
      required: ['prompt'],
    },
  },
  {
    name: 'phone_ai_status',
    description: 'Whether an iPhone is connected to PhoneGPU, which AI model is loaded on it, and which models are available.',
    inputSchema: { type: 'object', properties: {} },
  },
];

async function call(name, args) {
  if (name === 'phone_ai_status') {
    const s = await fetch(`${API}/api/status`).then(r => r.json());
    const models = await fetch(`${API}/v1/models`).then(r => r.json()).catch(() => ({ data: [] }));
    const phones = (s.workers || []).filter(w => w.ready);
    const ai = phones.find(w => w.isIphone)?.ai || phones[0]?.ai || null;
    return [
      !s.running ? 'PhoneGPU is off.' : phones.length ? `${phones.length} phone(s) connected.` : 'PhoneGPU is on but no phone is connected.',
      ai?.model ? `Loaded model: ${ai.model}.` : 'No model loaded yet (the first request loads one).',
      `Available models: ${(models.data || []).map(m => m.id).join(', ')}`,
    ].join('\n');
  }
  if (name === 'phone_ai_ask') {
    const messages = [];
    if (args.system) messages.push({ role: 'system', content: String(args.system) });
    messages.push({ role: 'user', content: String(args.prompt || '') });
    const r = await fetch(`${API}/v1/chat/completions`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages, model: args.model, max_tokens: Math.min(Number(args.max_tokens) || 512, 1024) }),
    });
    const out = await r.json();
    if (!r.ok) throw new Error(out.error?.message || `PhoneGPU answered ${r.status}`);
    return out.choices?.[0]?.message?.content || '(no answer)';
  }
  throw new Error(`unknown tool ${name}`);
}

const send = o => process.stdout.write(JSON.stringify(o) + '\n');
const rl = createInterface({ input: process.stdin });
rl.on('line', async line => {
  let m;
  try { m = JSON.parse(line); } catch { return; }
  if (m.id === undefined) return; // notifications
  const ok = result => send({ jsonrpc: '2.0', id: m.id, result });
  try {
    if (m.method === 'initialize') {
      ok({ protocolVersion: m.params?.protocolVersion || '2024-11-05', capabilities: { tools: {} },
        serverInfo: { name: 'phonegpu-phone-ai', version: '1.0.0' } });
    } else if (m.method === 'tools/list') {
      ok({ tools: TOOLS });
    } else if (m.method === 'tools/call') {
      try {
        ok({ content: [{ type: 'text', text: await call(m.params?.name, m.params?.arguments || {}) }] });
      } catch (e) {
        const msg = /fetch failed|ECONNREFUSED/.test(String(e.message) + String(e.cause?.code))
          ? 'PhoneGPU is not running: open the PhoneGPU app, turn it on and connect the iPhone.' : e.message;
        ok({ content: [{ type: 'text', text: msg }], isError: true });
      }
    } else if (m.method === 'ping') {
      ok({});
    } else {
      send({ jsonrpc: '2.0', id: m.id, error: { code: -32601, message: `method not found: ${m.method}` } });
    }
  } catch (e) {
    send({ jsonrpc: '2.0', id: m.id, error: { code: -32603, message: e.message } });
  }
});
