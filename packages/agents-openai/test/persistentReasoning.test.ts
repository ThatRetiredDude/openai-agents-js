import { z } from 'zod';
import { expect, it } from 'vitest';
import {
  Agent,
  Runner,
  run,
  RunState,
  ModelBehaviorError,
  MemorySession,
  shellTool,
  tool,
} from '@openai/agents-core';
import {
  toolSearchTool,
  OpenAIResponsesModel,
  OpenAIChatCompletionsModel,
} from '../src';
import OpenAI from 'openai';

const reasoning = {
  experimental: { persistent: { deadline: '24h' as const } },
};
const expiry = 'reasoning_deadline_exceeded';
const message = (text: string, phase = 'final_answer') => ({
  type: 'message',
  role: 'assistant',
  id: 'm' + text,
  phase,
  status: 'completed',
  content: [{ type: 'output_text', text, annotations: [] }],
});
const records = [
  {
    type: 'reasoning_deadline',
    id: 'd',
    deadline: '2026-12-23T12:00:00Z',
    reason: 'activated',
  },
  {
    type: 'current_time_reminder',
    id: 't',
    current_time: '2026-12-22T12:00:00Z',
  },
  { type: 'reasoning', id: 'r', summary: [], encrypted_content: 'opaque' },
  message('Working', 'commentary'),
  { type: 'clock_call', id: 'c', call_id: 'cc' },
  {
    type: 'clock_call_output',
    id: 'o',
    call_id: 'cc',
    output: '2026-12-22T12:00:00Z',
  },
];
const pause = {
  id: 'paused',
  status: 'incomplete',
  incomplete_details: { reason: expiry },
  output: records,
};
const done = { id: 'done', status: 'completed', output: [message('Done')] };

// Exercise the real client serializer and SSE parser with a private offline transport.
function fixture(replies: Record<string, any>[], completed: unknown[] = []) {
  const requests: Record<string, any>[] = [];
  const client = new OpenAI({
    apiKey: 'offline',
    fetch: async (_url, init) => {
      const body = JSON.parse(String(init?.body));
      const reply = replies[requests.length];
      requests.push(body);
      const frames = [
        ...(requests.length === 1 ? completed : []),
        { type: 'response.' + (reply.status ?? 'completed'), response: reply },
      ];
      return new Response(
        body.stream
          ? frames
              .map((frame) => 'data: ' + JSON.stringify(frame) + '\n\n')
              .join('')
          : JSON.stringify(reply),
        {
          headers: {
            'x-request-id': 'request-' + requests.length,
            'Content-Type': body.stream
              ? 'text/event-stream'
              : 'application/json',
          },
        },
      );
    },
  });
  const model = new OpenAIResponsesModel(client, 'offline');
  const agent = new Agent({
    name: 'Worker',
    model,
    modelSettings: { reasoning, store: false },
  });
  return { agent, requests, model, client };
}

it.each([true, false])(
  'preserves progress, clock and explicit renewal, stream=%s',
  async (stream) => {
    const { agent, requests } = fixture([
      {
        id: 'first',
        status: 'completed',
        end_turn: false,
        output: [message('Starting', 'commentary')],
      },
      pause,
      done,
    ]);
    const session = new MemorySession();
    const paused = stream
      ? await run(agent, 'Start', { stream: true, session })
      : await run(agent, 'Start', { session });
    if ('completed' in paused) await paused.completed;
    expect(paused.checkpointReason).toBe(expiry);
    expect(paused.interruptions).toEqual([]);
    expect(requests).toHaveLength(2);
    expect(paused.rawResponses.at(-1)?.requestId).toBe('request-2');
    const state = await RunState.fromString(agent, paused.state.toString());
    const update = OpenAIResponsesModel.persistentReasoningUpdate();
    state.addInput([update]);
    const result = stream
      ? await run(agent, state, { session })
      : await run(agent, state, { session, stream: true });
    if ('completed' in result) await result.completed;
    expect(result.finalOutput).toBe('Done');
    expect(result.state.usage.requests).toBe(3);
    for (const request of requests) {
      expect(request.reasoning).toEqual(reasoning);
      expect(request.tools).toEqual([{ type: 'clock' }]);
      expect(request.include).toContain('reasoning.encrypted_content');
    }
    expect(requests[2].input.slice(-7).map((x: any) => x.type)).toEqual([
      ...records.map((x) => x.type),
      'configuration_update',
    ]);
    expect(requests[2].input.at(-1)).toEqual(update);
    expect(requests[2].input.at(-5).encrypted_content).toBe('opaque');
    expect(
      (await session.getItems()).filter(
        (x) => x.type === 'configuration_update',
      ),
    ).toHaveLength(1);
  },
);
it.each([true, false])(
  'rejects unsafe incomplete output, stream=%s',
  async (stream) => {
    for (const response of [
      { ...pause, incomplete_details: { reason: 'max_output_tokens' } },
      { ...pause, output: records.slice(0, -1) },
      { ...pause, output: [message('Answer')] },
      { ...pause, output: [{ type: 'reasoning', id: 'r', summary: [] }] },
      {
        ...pause,
        output: [
          {
            type: 'function_call',
            name: 'lookup',
            arguments: '{}',
            call_id: 'call',
          },
        ],
      },
    ]) {
      const { agent, requests } = fixture([response]);
      await expect(
        (async () => {
          if (stream)
            await (
              await run(agent, 'Go', { stream: true })
            ).completed;
          else await run(agent, 'Go');
        })(),
      ).rejects.toBeInstanceOf(ModelBehaviorError);
      expect(requests).toHaveLength(1);
    }
  },
);
it('merges out-of-order done items before accepting a partial SSE checkpoint', async () => {
  const frames = records
    .map((item, output_index) => ({
      type: 'response.output_item.done',
      output_index,
      item,
    }))
    .reverse();
  const { agent } = fixture(
    [{ ...pause, output: [records[1], records[3]] }],
    frames,
  );
  const result = await run(agent, 'Go', { stream: true });
  await result.completed;
  expect(result.checkpointReason).toBe(expiry);
  expect(result.history.slice(1).map((i) => i.type)).toEqual(
    records.map((i) => i.type),
  );
});

it('requires worker settings even when the server owns replay', async () => {
  const { agent, requests, model } = fixture([pause, done]);
  const result = await run(agent, 'Go', { previousResponseId: 'first' });
  const ordinary = new Agent({ name: 'Worker', model });
  const restored = await RunState.fromString(ordinary, result.state.toString());
  await expect(run(ordinary, restored)).rejects.toThrow('every worker');
  expect(requests).toHaveLength(1);
  const update = OpenAIResponsesModel.persistentReasoningUpdate();
  result.state.addInput([update]);
  expect((await run(agent, result.state)).finalOutput).toBe('Done');
  expect(requests[1]).toMatchObject({
    previous_response_id: 'paused',
    input: [update],
  });
});
it('does not extend an exhausted budget', async () => {
  const { agent, requests } = fixture([pause, done]);
  const result = await run(agent, 'Go', { maxTurns: 1 });
  expect(result.state.hasRemainingTurns).toBe(false);
  await expect(run(agent, result.state)).rejects.toThrow('Max turns');
  expect(requests).toHaveLength(1);
});
it.each([false, true])(
  'checks renewal input before dispatch or persistence, stream=%s',
  async (stream) => {
    const { agent, requests } = fixture([pause, done]);
    const session = new MemorySession();
    const { state } = await run(agent, 'Go', { session });
    state.addInput([OpenAIResponsesModel.persistentReasoningUpdate()]);
    agent.inputGuardrails.push({
      name: 'stop',
      runInParallel: true,
      execute: async () => ({ tripwireTriggered: true, outputInfo: 'blocked' }),
    });
    await expect(
      (async () => {
        if (stream)
          await (
            await run(agent, state, { stream: true, session })
          ).completed;
        else await run(agent, state, { session });
      })(),
    ).rejects.toThrow();
    expect(requests).toHaveLength(1);
    expect(state.pendingInput).toHaveLength(1);
    expect(state.checkpointReason).toBe(expiry);
    expect(
      (await session.getItems()).some((i) => i.type === 'configuration_update'),
    ).toBe(false);
  },
);
it.each([false, true])(
  'requires a fresh filtered renewal without consuming the last turn, stream=%s',
  async (stream) => {
    const { agent, requests } = fixture([{ ...pause, output: [] }, done]);
    const update = OpenAIResponsesModel.persistentReasoningUpdate();
    const session = new MemorySession();
    const { state } = await run(agent, [update], { maxTurns: 2, session });
    const resume = async (drop: boolean) => {
      const runner = new Runner({
        callModelInputFilter: ({ modelData }) => ({
          ...modelData,
          input: drop ? modelData.input.slice(0, -1) : modelData.input,
        }),
      });
      const result = stream
        ? await runner.run(agent, state, { stream: true, session })
        : await runner.run(agent, state, { session });
      if ('completed' in result) await result.completed;
      return result.finalOutput;
    };

    await expect(resume(false)).rejects.toThrow('renewal');
    state.addInput([update]);
    await expect(resume(true)).rejects.toThrow('renewal');
    expect(state.checkpointReason).toBe(expiry);
    expect(state.hasRemainingTurns).toBe(true);
    expect(state.pendingInput).toEqual([update]);
    expect(await session.getItems()).toEqual([update]);
    expect(requests).toHaveLength(1);
    expect(await resume(false)).toBe('Done');
    expect(requests).toHaveLength(2);
    expect(requests[1].input).toEqual([update, update]);
  },
);
it('fails before dispatch on conflicts and keeps the pause retriable', async () => {
  const { agent, requests } = fixture([pause, done]);
  await expect(run(agent, 'Go', { conversationId: 'conv' })).rejects.toThrow(
    'Conversations',
  );
  const { state } = await run(agent, 'Go', { maxTurns: 2 });
  state.addInput([OpenAIResponsesModel.persistentReasoningUpdate()]);
  agent.modelSettings.providerData = { extraBody: { tools: [] } };
  await expect(run(agent, state)).rejects.toThrow('Conflicting');
  expect(state.hasRemainingTurns).toBe(true);
  expect(state.checkpointReason).toBe(expiry);
  delete agent.modelSettings.providerData;
  const restored = await RunState.fromString(agent, state.toString());
  await expect(
    run(agent, restored, {
      callModelInputFilter: ({ modelData }) => ({
        ...modelData,
        input: modelData.input.filter(
          (item) => item.type !== 'configuration_update',
        ),
      }),
    }),
  ).rejects.toThrow('renewal');
  expect((await run(agent, restored)).finalOutput).toBe('Done');
  expect(
    requests[1].input.filter(
      (item: any) => item.type === 'configuration_update',
    ),
  ).toHaveLength(1);
  expect(requests).toHaveLength(2);
});

it.each([true, false])(
  'continues after a hosted clock only when requested, continue=%s',
  async (again) => {
    const { agent, requests } = fixture([
      {
        id: 'clock',
        status: 'completed',
        output: records.slice(-2),
        end_turn: !again,
      },
      done,
    ]);
    agent.modelSettings.toolChoice = 'required';
    const result = await run(agent, 'Go');
    expect(result.finalOutput).toBe(again ? 'Done' : '');
    expect(requests).toHaveLength(again ? 2 : 1);
    expect(requests[0].tool_choice).toEqual('required');
    if (again) expect(requests[1].tool_choice).not.toBe('required');
  },
);

it('requires native settings for a saved v0.25 unknown provider record', async () => {
  const { agent, model, requests } = fixture([done]);
  const input = [
    {
      type: 'unknown' as const,
      providerData: OpenAIResponsesModel.persistentReasoningUpdate(),
    },
  ];
  await expect(
    run(new Agent({ name: 'Worker', model }), input),
  ).rejects.toThrow('every worker');
  expect(requests).toHaveLength(0);
  await run(agent, input);
  expect(requests[0].input).toEqual([
    OpenAIResponsesModel.persistentReasoningUpdate(),
  ]);
});
it.each([false, true])(
  'local adapter rejection leaves the last renewal available, stream=%s',
  async (stream) => {
    const { agent, client, requests } = fixture([pause, done]);
    const { state } = await run(agent, 'Go', { maxTurns: 2 });
    state.addInput([OpenAIResponsesModel.persistentReasoningUpdate()]);
    const chat = new Agent({
      name: 'Worker',
      model: new OpenAIChatCompletionsModel(client, 'offline'),
      modelSettings: { reasoning },
    });
    const copy = await RunState.fromString(chat, state.toString());
    await expect(
      (async () => {
        if (stream) await (await run(chat, copy, { stream: true })).completed;
        else await run(chat, copy);
      })(),
    ).rejects.toThrow('standard Responses');
    expect(copy.checkpointReason).toBe(expiry);
    expect(copy.hasRemainingTurns).toBe(true);
    expect(
      (await run(agent, await RunState.fromString(agent, copy.toString())))
        .finalOutput,
    ).toBe('Done');
    expect(requests).toHaveLength(2);
  },
);
it.each([false, true])(
  'replaces session history with an encrypted checkpoint summary, stream=%s',
  async (stream) => {
    const summary = {
      type: 'compaction',
      id: 'cmp',
      encrypted_content: 'sealed',
    };
    const { agent, requests } = fixture([
      { ...pause, output: [summary, records[0]] },
      done,
    ]);
    const session = new MemorySession();
    const result = stream
      ? await run(agent, 'Go', { stream: true, session })
      : await run(agent, 'Go', { session });
    if ('completed' in result) await result.completed;
    expect(result.checkpointReason).toBe(expiry);
    expect((await session.getItems())[0]).toMatchObject(summary);
    const restored = await RunState.fromString(agent, result.state.toString());
    restored.addInput([OpenAIResponsesModel.persistentReasoningUpdate()]);
    await run(agent, restored, { session });
    expect(
      requests[1].input.filter((i: any) => i.type === 'compaction'),
    ).toHaveLength(1);
  },
);
it.each([true, false])(
  'reconciles a renewal across workers when committed=%s',
  async (committed) => {
    class Session extends MemorySession {
      armed = true;
      async addItems(items: Parameters<MemorySession['addItems']>[0]) {
        if (
          this.armed &&
          items.some((i) => i.type === 'configuration_update')
        ) {
          this.armed = false;
          if (committed) await super.addItems(items);
          throw new Error('append lost');
        }
        await super.addItems(items);
      }
    }
    const session = new Session();
    const { agent, requests } = fixture([pause, done]);
    const { state } = await run(agent, 'Go', { session, maxTurns: 2 });
    state.addInput([OpenAIResponsesModel.persistentReasoningUpdate()]);
    await expect(run(agent, state, { session })).rejects.toThrow('append lost');
    expect(requests).toHaveLength(1);
    expect(state.hasRemainingTurns).toBe(true);
    const restored = await RunState.fromString(agent, state.toString());
    const result = await run(agent, restored, { session, stream: true });
    await result.completed;
    expect(result.finalOutput).toBe('Done');
    expect(
      (await session.getItems()).filter(
        (i) => i.type === 'configuration_update',
      ),
    ).toHaveLength(1);
    expect(
      requests[1].input.filter((i: any) => i.type === 'configuration_update'),
    ).toHaveLength(1);
  },
);
it.each([false, true])(
  'recovers commentary before local shell approval only, hosted=%s',
  async (hosted) => {
    const call = {
      type: 'shell_call',
      call_id: 'call',
      id: 'sh',
      status: 'completed',
      action: { commands: ['echo offline'] },
    };
    const { agent } = fixture(
      [
        { id: 'shell', output: [call] },
        { id: 'final', output: done.output },
      ],
      [records[3], call].map((item, output_index) => ({
        type: 'response.output_item.done',
        item,
        output_index,
      })),
    );
    agent.tools.push(
      hosted
        ? shellTool({ environment: { type: 'container_auto' } })
        : shellTool({
            needsApproval: true,
            shell: { run: async () => ({ output: [] }) },
          }),
    );
    const result = await run(agent, 'Go', { stream: true });
    if (hosted) {
      await expect(result.completed).rejects.toBeInstanceOf(ModelBehaviorError);
      return;
    }
    await result.completed;
    expect(result.interruptions).toHaveLength(1);
    expect(result.rawResponses[0].requestId).toBe('request-1');
    result.state.approve(result.interruptions[0]);
    const resumed = await run(agent, result.state, { stream: true });
    await resumed.completed;
    expect(resumed.finalOutput).toBe('Done');
    expect(resumed.rawResponses[1].requestId).toBe('request-2');
  },
);

it.each(['low', 'high'])(
  'uses the latest wrapped effort when checking a compaction echo, echo=%s',
  async (effort) => {
    const summary = {
      type: 'compaction',
      id: 'cmp',
      encrypted_content: 'sealed',
    };
    const { model } = fixture([
      {
        ...done,
        output: [
          summary,
          { id: 'u', type: 'configuration_update', reasoning: { effort } },
          ...done.output,
        ],
      },
    ]);
    const agent = new Agent({ name: 'Worker', model });
    const result = run(agent, [
      { type: 'configuration_update', reasoning: { effort: 'high' } },
      {
        type: 'unknown',
        providerData: {
          type: 'configuration_update',
          reasoning: { effort: 'low' },
        },
      },
    ]);
    if (effort === 'low') expect((await result).finalOutput).toBe('Done');
    else await expect(result).rejects.toThrow('Only the application');
  },
);

it.each([true, false])(
  'replays only the terminal function status, supplied by terminal=%s',
  async (terminalStatus) => {
    const call = {
      type: 'function_call',
      call_id: 'call',
      name: 'lookup',
      arguments: '{}',
    };
    const completed = { ...call, status: 'completed' };
    const terminal = terminalStatus ? completed : call;
    const { agent, requests } = fixture(
      [{ id: 'work', status: 'completed', output: [terminal] }, done],
      [records[3], terminalStatus ? call : completed].map(
        (item, output_index) => ({
          type: 'response.output_item.done',
          item,
          output_index,
        }),
      ),
    );
    let calls = 0;
    agent.tools.push(
      tool({
        name: 'lookup',
        description: 'Lookup',
        parameters: z.object({}),
        execute: async () => {
          calls++;
          return 'found';
        },
      }),
    );
    const result = await run(agent, 'Go', { stream: true });
    await result.completed;
    expect(result.finalOutput).toBe('Done');
    expect(calls).toBe(1);
    expect(
      requests[1].input.find((item: any) => item.type === 'function_call'),
    ).toEqual(terminal);
  },
);

it.each(['pending', 'answered', 'server'])(
  'only recovers commentary for pending client search, %s',
  async (kind) => {
    const execution = kind === 'server' ? 'server' : 'client';
    const call = {
      type: 'tool_search_call',
      id: 'search',
      call_id: 'c',
      execution,
      status: 'completed',
      arguments: { query: 'lookup' },
    };
    const output = [
      call,
      ...(kind === 'answered'
        ? [
            {
              type: 'tool_search_output',
              id: 'out',
              call_id: 'c',
              status: 'completed',
              execution,
              tools: [],
            },
          ]
        : []),
    ];
    const { agent, requests } = fixture(
      [{ id: 'work', status: 'completed', output }, done],
      [
        {
          type: 'response.output_item.done',
          item: records[3],
          output_index: 0,
        },
      ],
    );
    let calls = 0;
    agent.tools.push(
      toolSearchTool({
        execution: 'client',
        execute: async () => {
          calls++;
          return null;
        },
      }),
    );
    const result = await run(agent, 'Go', { stream: true });
    if (kind === 'pending') {
      await result.completed;
      expect(result.finalOutput).toBe('Done');
      expect(requests[1].input.map((item: any) => item.type).slice(-3)).toEqual(
        ['message', 'tool_search_call', 'tool_search_output'],
      );
      expect(calls).toBe(1);
    } else {
      await expect(result.completed).rejects.toBeInstanceOf(ModelBehaviorError);
      expect(calls).toBe(0);
    }
  },
);

it('allows explicitly clearing inherited effort but rejects an active effort', async () => {
  const { agent, requests } = fixture([done]);
  const runner = new Runner({
    modelSettings: { reasoning: { effort: 'high' } },
  });
  await expect(runner.run(agent, 'Go')).rejects.toThrow(
    'Omit reasoning.effort',
  );
  expect(requests).toHaveLength(0);
  agent.modelSettings.reasoning = { ...reasoning, effort: null };
  expect((await runner.run(agent, 'Go')).finalOutput).toBe('Done');
  expect(requests[0].reasoning.experimental).toEqual(reasoning.experimental);
  expect(requests[0].reasoning.effort ?? null).toBeNull();
});

it.each([
  { stream: false, chat: false },
  { stream: true, chat: false },
  { stream: false, chat: true },
])(
  'validates the current worker before approved actions, stream=$stream, chat=$chat',
  async ({ stream, chat }) => {
    const { agent, requests, client } = fixture([
      {
        id: 'work',
        status: 'completed',
        output: [
          {
            type: 'function_call',
            id: 'f',
            call_id: 'c',
            name: 'write',
            arguments: '{}',
          },
        ],
      },
      done,
    ]);
    let actions = 0;
    agent.tools.push(
      tool({
        name: 'write',
        description: 'Write',
        parameters: z.object({}),
        needsApproval: true,
        execute: async () => {
          actions++;
          return 'saved';
        },
      }),
    );
    const paused = await run(agent, 'Go', { maxTurns: 2 });
    const worker = agent.clone(
      chat
        ? { model: new OpenAIChatCompletionsModel(client, 'offline') }
        : { modelSettings: {} },
    );
    const state = await RunState.fromString(worker, paused.state.toString());
    state.approve(state.getInterruptions()[0]);
    const runner = new Runner();
    const update = OpenAIResponsesModel.persistentReasoningUpdate();
    if (chat) state.addInput([update]);
    else runner.on('agent_tool_start', () => state.addInput([update]));
    const attempt = stream
      ? runner
          .run(worker, state, { stream: true })
          .then((result) => result.completed)
      : runner.run(worker, state);
    await expect(attempt).rejects.toThrow(
      chat ? 'standard Responses' : 'every worker',
    );
    expect(actions).toBe(0);
    expect(requests).toHaveLength(1);
    expect(state.pendingInput).toEqual([update]);
    const restored = await RunState.fromString(agent, state.toString());
    const resumed = await run(agent, restored);
    expect(resumed.finalOutput).toBe('Done');
    expect(actions).toBe(1);
    expect(requests).toHaveLength(2);
  },
);
