import { describe, it, expect, beforeAll } from 'vitest';
import {
  Agent,
  MemorySession,
  run,
  RunInputItem,
  RunMessageOutputItem,
  RunState,
  RunToolCallOutputItem,
  setDefaultModelProvider,
  setTracingDisabled,
  tool,
  type RunItem,
} from '../src/index';
import { z } from 'zod';
import { ScriptedModelProvider } from './stubs';
import {
  getTransferMessage,
  handoff,
  type HandoffInputData,
} from '../src/handoff';
import { RunContext } from '../src/runContext';
import {
  assistantMessage,
  functionCall,
  modelStreamResponder,
  ScriptedModel,
  type ScriptedModelInput,
} from '../src/testing';
import * as protocol from '../src/types/protocol';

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

  describe('an inputFilter that rewrites history the Session already has', () => {
    const note = (agent: Agent<any, any>, id = 'note') =>
      new RunMessageOutputItem(
        assistantMessage('Card ends in 4242', { id }),
        agent,
      );
    const mask = ({ rawItem, agent }: RunToolCallOutputItem) =>
      new RunToolCallOutputItem(
        { ...rawItem, output: 'masked' } as typeof rawItem,
        agent,
        'masked',
      );
    const reword = (item: RunItem) =>
      item instanceof RunInputItem
        ? new RunInputItem(
            { role: 'user', content: 'My card' },
            item.agent,
            item.inputId,
          )
        : item instanceof RunMessageOutputItem
          ? new RunMessageOutputItem(
              assistantMessage('Checking', { id: item.rawItem.id }),
              item.agent,
            )
          : item;
    const isText = (item: RunItem) =>
      item instanceof RunInputItem || item instanceof RunMessageOutputItem;
    const savedIds = async (session: MemorySession) =>
      (await session.getItems()).map((item: any) =>
        item.callId
          ? `${item.type === 'function_call' ? '>' : '<'}${item.callId}`
          : (item.id ?? item.role),
      );
    const lookup = ['msg-2', '>lookup', '<lookup'];
    const sameId = ['msg-1', '>lookup', '<lookup'];
    const rewrites: [
      name: string,
      rewritten: string[],
      rewrite: (items: RunItem[], agent: Agent<any, any>) => RunItem[],
      lookupMessageId?: string,
    ][] = [
      ['replaces it with a note', ['note'], (_, agent) => [note(agent)]],
      ['starts with a note', lookup, (items, agent) => [note(agent), ...items]],
      [
        'drops the reasoning and ends with a note',
        [...lookup, 'note'],
        (items, agent) => [...items.slice(1), note(agent)],
      ],
      [
        'moves the first message to the end',
        [...lookup, 'msg-1'],
        ([reasoning, first, ...rest]) => [reasoning, ...rest, first],
      ],
      [
        'repeats the first message at the end',
        [...lookup, 'msg-1'],
        (items) => [...items, reword(items[1])],
      ],
      [
        'masks tool outputs',
        lookup,
        (items) =>
          items
            .slice(2)
            .map((item) =>
              item instanceof RunToolCallOutputItem ? mask(item) : item,
            ),
      ],
      [
        'keeps only the text and rewords it',
        ['msg-2'],
        (items) => items.filter(isText).map(reword),
      ],
      [
        'keeps only the text, a message ID repeats',
        ['msg-1'],
        (items) => items.filter(isText),
        'msg-1',
      ],
      [
        'keeps the last turn, a message ID repeats',
        sameId,
        (items) => items.slice(-3),
        'msg-1',
      ],
      [
        'rewords the text, a message ID repeats',
        sameId,
        (items) => items.map(reword),
        'msg-1',
      ],
    ];

    describe.each([
      ['approval', false],
      ['approval', true],
      ['stop', true],
    ])('after %s (stream=%s)', (pause, stream) => {
      it.each(rewrites)(
        '%s',
        async (_, rewritten, rewrite, lookupMessageId = 'msg-2') => {
          const controller = new AbortController();
          const reasoning = (id: string): protocol.ReasoningItem => ({
            type: 'reasoning',
            id,
            content: [],
          });
          const turns: ScriptedModelInput[] = [
            [
              reasoning('rs-1'),
              assistantMessage('Checking the card', { id: 'msg-1' }),
              functionCall('card', {}, { callId: 'card' }),
            ],
            [
              assistantMessage('Looking it up', { id: lookupMessageId }),
              functionCall('lookup', {}, { callId: 'lookup' }),
            ],
            [
              reasoning('rs-2'),
              functionCall('transfer_to_Refunds', {}, { callId: 'transfer' }),
            ],
          ];
          if (pause === 'stop') {
            turns.splice(
              1,
              0,
              modelStreamResponder(({ request }) => {
                controller.abort();
                request.signal?.throwIfAborted();
                return [];
              }),
            );
          }
          const refunds = new Agent({
            name: 'Refunds',
            model: new ScriptedModel([
              [assistantMessage('Done', { id: 'done' })],
            ]),
          });
          const agent: Agent<any, any> = new Agent({
            name: 'Desk',
            model: new ScriptedModel(turns),
            tools: ['card', 'lookup'].map((name) =>
              tool({
                name,
                description: name,
                parameters: z.object({}),
                needsApproval: name === 'card' && pause === 'approval',
                execute: async () => `${name} result`,
              }),
            ),
            handoffs: [
              handoff(refunds, {
                inputFilter: (data) => ({
                  ...data,
                  preHandoffItems: rewrite(data.preHandoffItems, agent),
                }),
              }),
            ],
          });
          const session = new MemorySession();
          const runOnce = async (input: any, signal?: AbortSignal) => {
            if (!stream) return run(agent, input, { session });
            const result = await run(agent, input, {
              session,
              stream: true,
              signal,
            });
            await result.completed;
            return result;
          };

          let { state } = await runOnce('Refund me', controller.signal);
          if (pause === 'approval') {
            state = await RunState.fromString(agent, state.toString());
            state.approve(state.getInterruptions()[0]);
            state.addInput('Card 4242');
          }
          const result = await runOnce(state);

          expect(result.finalOutput).toBe('Done');
          expect(await savedIds(session)).toEqual([
            'user',
            'rs-1',
            'msg-1',
            '>card',
            '<card',
            ...(pause === 'approval' ? ['user'] : []),
            ...rewritten,
            'rs-2',
            '>transfer',
            '<transfer',
            'done',
          ]);
        },
      );
    });

    it('saves the note of every handoff', async () => {
      const refunds = new Agent({
        name: 'Refunds',
        model: new ScriptedModel([[assistantMessage('Done', { id: 'done' })]]),
      });
      const summarize = (id: string) => (data: HandoffInputData) => ({
        ...data,
        preHandoffItems: [note(refunds, id)],
      });
      const desk = new Agent({
        name: 'Desk',
        model: new ScriptedModel([
          [functionCall('card', {}, { callId: 'card' })],
          [functionCall('transfer_to_Refunds', {}, { callId: 'to-refunds' })],
        ]),
        tools: [
          tool({
            name: 'card',
            description: 'card',
            parameters: z.object({}),
            needsApproval: true,
            execute: async () => 'card result',
          }),
        ],
        handoffs: [handoff(refunds, { inputFilter: summarize('note-2') })],
      });
      const front = new Agent({
        name: 'Front',
        model: new ScriptedModel([
          [functionCall('transfer_to_Desk', {}, { callId: 'to-desk' })],
        ]),
        handoffs: [handoff(desk, { inputFilter: summarize('note-1') })],
      });
      const session = new MemorySession();

      const { state } = await run(front, 'Refund me', { session });
      state.approve(state.getInterruptions()[0]);
      await run(front, state, { session });

      expect(await savedIds(session)).toEqual([
        'user',
        'note-1',
        '>to-desk',
        '<to-desk',
        '>card',
        '<card',
        'note-2',
        '>to-refunds',
        '<to-refunds',
        'done',
      ]);
    });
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
});
