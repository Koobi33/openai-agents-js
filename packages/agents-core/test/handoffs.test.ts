import { describe, it, expect, beforeAll, vi } from 'vitest';
import {
  Agent,
  run,
  RunState,
  setDefaultModelProvider,
  setTracingDisabled,
  tool,
} from '../src/index';
import {
  assistantMessage,
  functionCall,
  modelStreamResponder,
  ScriptedModel,
} from '../src/testing';
import { z } from 'zod';
import { ScriptedModelProvider } from './stubs';
import { getTransferMessage, handoff } from '../src/handoff';
import { RunContext } from '../src/runContext';

describe('Agent + handoffs', () => {
  beforeAll(() => {
    setTracingDisabled(true);
    setDefaultModelProvider(new ScriptedModelProvider());
  });

  it('should resolve its valid finalOuptut type', async () => {
    const agentA = new Agent({
      name: 'Agent A',
      outputType: z.object({
        a: z.string(),
      }),
    });
    const agentB = new Agent({
      name: 'Agent B',
      outputType: z.object({
        b: z.optional(z.number()),
      }),
    });
    const agentC = Agent.create({
      name: 'Agent C',
      outputType: z.object({
        c: z.boolean(),
      }),
      handoffs: [agentA, agentB],
    });
    const agentD = Agent.create({
      name: 'Agent D',
      outputType: z.object({
        d: z.string(),
      }),
      handoffs: [agentC],
    });
    // The default scripted model returns text output.
    const agentE = Agent.create({
      name: 'Agent E',
      handoffs: [agentD],
    });

    const result = await run(agentE, 'Hey!');

    // Verifying the types of the final output
    // If it does not work here, TS transpilation fails
    const finalOutput:
      | string
      | { a: string }
      | { b?: number }
      | { c: boolean }
      | { d: string }
      | undefined = result.finalOutput;
    expect(finalOutput).toBeDefined();
  });

  it('getTransferMessage', async () => {
    const result = getTransferMessage(
      new Agent({
        name: 'Agent A',
        outputType: z.object({ a: z.string() }),
      }),
    );
    expect(result).toBe('{"assistant":"Agent A"}');
  });

  it('getTransferMessage produces valid JSON', () => {
    const result = getTransferMessage(
      new Agent({
        name: 'Agent A',
        outputType: z.object({ a: z.string() }),
      }),
    );
    expect(JSON.parse(result)).toEqual({ assistant: 'Agent A' });
  });

  it('Handoff#getHandoffAsFunctionTool', async () => {
    const agent = new Agent({
      name: 'Agent A',
      outputType: z.object({
        a: z.string(),
      }),
    });
    const result = handoff(agent).getHandoffAsFunctionTool();
    expect(result).toEqual({
      type: 'function' as const,
      name: 'transfer_to_Agent_A',
      description: 'Handoff to the Agent A agent to handle the request. ',
      parameters: {
        type: 'object',
        properties: {},
        required: [],
        additionalProperties: false,
      },
      strict: true,
    });
  });

  it('filters handoffs using isEnabled predicates', async () => {
    const subAgent = new Agent({
      name: 'Sub Agent',
      instructions: 'sub',
    });

    const mainAgent = new Agent<{ allow: boolean }>({
      name: 'Main',
      instructions: 'main',
      handoffs: [
        handoff(subAgent, {
          isEnabled: ({
            runContext,
          }: {
            runContext: RunContext<unknown>;
            agent: Agent<any, any>;
          }) => (runContext.context as { allow: boolean }).allow,
        }),
      ],
    });

    const disabled = await mainAgent.getEnabledHandoffs(
      new RunContext({ allow: false }),
    );
    expect(disabled).toEqual([]);

    const enabled = await mainAgent.getEnabledHandoffs(
      new RunContext({ allow: true }),
    );
    expect(enabled.map((h) => h.agentName)).toEqual(['Sub Agent']);
  });

  it('supports object argument in handoff isEnabled option', async () => {
    const subAgent = new Agent({
      name: 'Obj Agent',
      instructions: 'sub',
    });

    const mainAgent = new Agent<{ allow: boolean }>({
      name: 'Main',
      instructions: 'main',
      handoffs: [
        handoff(subAgent, {
          isEnabled: ({
            runContext,
            agent,
          }: {
            runContext: RunContext<unknown>;
            agent: Agent<any, any>;
          }) => {
            expect(agent).toBe(mainAgent);
            return (runContext.context as { allow: boolean }).allow;
          },
        }),
      ],
    });

    const enabled = await mainAgent.getEnabledHandoffs(
      new RunContext({ allow: true }),
    );
    expect(enabled.map((h) => h.agentName)).toEqual(['Obj Agent']);

    const disabled = await mainAgent.getEnabledHandoffs(
      new RunContext({ allow: false }),
    );
    expect(disabled).toEqual([]);
  });

  it('enables layered handoffs based on language preference', async () => {
    type LanguagePreference = 'spanish_only' | 'french_spanish' | 'european';

    type AppContext = {
      languagePreference: LanguagePreference;
    };

    const spanishAgent = new Agent<AppContext>({
      name: 'spanish_agent',
      instructions: 'Reply in Spanish.',
    });
    const frenchAgent = new Agent<AppContext>({
      name: 'french_agent',
      instructions: 'Reply in French.',
    });
    const italianAgent = new Agent<AppContext>({
      name: 'italian_agent',
      instructions: 'Reply in Italian.',
    });

    const triageAgent = new Agent<AppContext>({
      name: 'triage',
      instructions: 'Delegate to specialists when available.',
      handoffs: [
        handoff(spanishAgent, {
          isEnabled: true,
        }),
        handoff(frenchAgent, {
          isEnabled: ({ runContext }) =>
            ['french_spanish', 'european'].includes(
              runContext.context.languagePreference,
            ),
        }),
        handoff(italianAgent, {
          isEnabled: ({ runContext }) =>
            runContext.context.languagePreference === 'european',
        }),
      ],
    });

    const collect = async (preference: LanguagePreference) =>
      (
        await triageAgent.getEnabledHandoffs(
          new RunContext<AppContext>({ languagePreference: preference }),
        )
      ).map((handoffInstance) => handoffInstance.agentName);

    await expect(collect('spanish_only')).resolves.toEqual(['spanish_agent']);
    await expect(collect('french_spanish')).resolves.toEqual([
      'spanish_agent',
      'french_agent',
    ]);
    await expect(collect('european')).resolves.toEqual([
      'spanish_agent',
      'french_agent',
      'italian_agent',
    ]);
  });

  it.each([
    ['local history', undefined],
    ['a server conversation', 'conv_1'],
  ])(
    'restores a run stopped before the handoff target answers, with %s',
    async (_history, conversationId) => {
      const stop = new AbortController();
      const targetModel = new ScriptedModel([
        modelStreamResponder(async ({ request }) => {
          stop.abort();
          request.signal?.throwIfAborted();
          return [];
        }),
        [assistantMessage('done')],
      ]);
      const target = new Agent({ name: 'Target', model: targetModel });
      const lookup = vi.fn(async () => 'found');
      const source = new Agent({
        name: 'Source',
        model: new ScriptedModel([
          [
            functionCall('lookup', '{}', { callId: 'lookup' }),
            functionCall('transfer_to_Target', '{}', { callId: 'transfer' }),
          ],
        ]),
        tools: [
          tool({
            name: 'lookup',
            description: 'lookup',
            parameters: z.object({}),
            execute: lookup,
          }),
        ],
        handoffs: [target],
      });
      const stopped = await run(source, 'hi', {
        stream: true,
        signal: stop.signal,
        conversationId,
      });
      await stopped.completed;

      const state = await RunState.fromString(source, stopped.state.toString());
      const resumed = await run(source, state);

      expect(resumed.finalOutput).toBe('done');
      expect(resumed.lastAgent).toBe(target);
      expect(lookup).toHaveBeenCalledOnce();
      const [first, second] = targetModel.calls;
      expect(second.request.input).toEqual(first.request.input);
    },
  );

  it('restores a server conversation that owes output for an ignored handoff', async () => {
    const targetModel = new ScriptedModel([
      [assistantMessage('done')],
      [assistantMessage('done')],
    ]);
    const target = new Agent({ name: 'Target', model: targetModel });
    const lookup = tool({
      name: 'lookup',
      description: 'lookup',
      parameters: z.object({}),
      deferLoading: true,
      execute: async () => 'found',
    });
    let isEnabled = true;
    const once = tool({
      name: 'once',
      description: 'once',
      parameters: z.object({}),
      isEnabled: () => isEnabled,
      execute: async () => {
        isEnabled = false;
        return 'done';
      },
    });
    const providerData = { execution: 'server', call_id: null };
    const source = new Agent({
      name: 'Source',
      model: new ScriptedModel([
        [
          {
            type: 'tool_search_call',
            status: 'completed',
            arguments: { paths: ['lookup'] },
            providerData,
          },
          {
            type: 'tool_search_output',
            status: 'completed',
            tools: [
              {
                type: 'function',
                name: 'lookup',
                description: 'lookup',
                parameters: lookup.parameters,
                strict: true,
                defer_loading: true,
              },
            ],
            providerData,
          },
          functionCall('lookup', '{}', { callId: 'lookup' }),
          functionCall('once', '{}', { callId: 'once' }),
          functionCall('transfer_to_Target', '{}', { callId: 'transfer' }),
          functionCall('transfer_to_Other', '{}', { callId: 'ignored' }),
        ],
      ]),
      tools: [
        lookup,
        once,
        {
          type: 'hosted_tool',
          name: 'tool_search',
          providerData: { type: 'tool_search', execution: 'server' },
        },
      ],
      handoffs: [target, new Agent({ name: 'Other' })],
    });
    const { state } = await run(source, 'hi', {
      conversationId: 'conv_1',
      maxTurns: 1,
    }).catch((error) => error);
    const saved = state.toString();

    await run(source, state, { maxTurns: 2 });
    await run(source, await RunState.fromString(source, saved), {
      maxTurns: 2,
    });

    const [live, restored] = targetModel.calls;
    expect(live.request.input).toContainEqual(
      expect.objectContaining({
        type: 'function_call_result',
        callId: 'ignored',
      }),
    );
    expect(restored.request.input).toEqual(live.request.input);
  });

  it.each([
    ['local history', undefined],
    ['a server conversation', 'conv_1'],
  ])(
    'restores a finished handoff that has since been disabled, with %s',
    async (_history, conversationId) => {
      let isEnabled = true;
      const target = new Agent({
        name: 'Target',
        model: new ScriptedModel([[assistantMessage('done')]]),
      });
      const source = new Agent({
        name: 'Source',
        model: new ScriptedModel([
          [functionCall('transfer_to_Target', '{}', { callId: 'transfer' })],
        ]),
        handoffs: [
          handoff(target, {
            isEnabled: () => isEnabled,
            onHandoff: () => {
              isEnabled = false;
            },
          }),
        ],
      });
      const { state } = await run(source, 'hi', {
        conversationId,
        maxTurns: 1,
      }).catch((error) => error);

      const resumed = await run(
        source,
        await RunState.fromString(source, state.toString()),
        { maxTurns: 2 },
      );

      expect(resumed.finalOutput).toBe('done');
      expect(resumed.lastAgent).toBe(target);
    },
  );
});
