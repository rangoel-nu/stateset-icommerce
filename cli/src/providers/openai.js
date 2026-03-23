/**
 * OpenAI Provider for StateSet iCommerce
 *
 * Uses Chat Completions for chat-only requests and the Responses API for
 * tool-calling loops.
 *
 * Models: gpt-4o, gpt-4, o1, o1-mini
 * Requires: OPENAI_API_KEY environment variable
 */

import { ModelProvider, DEFAULT_MAX_TOKENS } from './base.js';
import { PROVIDERS } from '../config.js';

const API_URL = 'https://api.openai.com/v1/chat/completions';
const RESPONSES_API_URL = 'https://api.openai.com/v1/responses';

function extractResponseText(response) {
  if (typeof response?.output_text === 'string' && response.output_text.length > 0) {
    return response.output_text;
  }

  const chunks = [];
  for (const item of response?.output || []) {
    if (item?.type === 'message' && Array.isArray(item.content)) {
      for (const part of item.content) {
        if (part?.type === 'output_text' && typeof part.text === 'string') {
          chunks.push(part.text);
        }
      }
    }
  }

  return chunks.join('');
}

function normalizeResponsesUsage(usage = {}) {
  return {
    inputTokens: usage.input_tokens || 0,
    outputTokens: usage.output_tokens || 0,
  };
}

function normalizeResponsesTools(tools = []) {
  return (Array.isArray(tools) ? tools : []).map((tool) => {
    if (tool?.type === 'function' && tool.function && typeof tool.function === 'object') {
      return {
        type: 'function',
        name: tool.function.name,
        description: tool.function.description,
        parameters: tool.function.parameters || { type: 'object', properties: {} },
      };
    }

    return tool;
  });
}

export class OpenAIProvider extends ModelProvider {
  constructor() {
    super('openai', PROVIDERS.openai);
  }

  async isAvailable() {
    return !!this.getApiKey();
  }

  /**
   * @param {import('./base.js').ChatMessage[]} messages
   * @param {import('./base.js').ChatOptions} [options]
   * @returns {Promise<import('./base.js').ChatResult>}
   */
  async chat(messages, options = {}) {
    const apiKey = options.apiKey || this.getApiKey();
    if (!apiKey) {
      throw new Error('OpenAI API key not set. Set OPENAI_API_KEY environment variable.');
    }

    const model = this.resolveModel(options.model);
    const maxTokens = options.maxTokens || DEFAULT_MAX_TOKENS;
    const temperature = options.temperature ?? 0.7;
    const stream = options.stream || false;

    const body = {
      model,
      messages: messages.map((m) => ({ role: m.role, content: m.content })),
      max_tokens: maxTokens,
      temperature,
      stream,
    };

    // o1 models don't support system messages or temperature
    if (model.startsWith('o1')) {
      body.messages = body.messages.filter((m) => m.role !== 'system');
      delete body.temperature;
    }

    const res = await fetch(API_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify(body),
      signal: options.signal,
    });

    if (!res.ok) {
      const err = await res.text().catch(() => 'Unknown error');
      throw new Error(`OpenAI API error ${res.status}: ${err}`);
    }

    if (stream) {
      return this._handleStream(res, model, options.onPartialMessage);
    }

    const data = await res.json();
    const text = data.choices?.[0]?.message?.content || '';
    const usage = {
      inputTokens: data.usage?.prompt_tokens || 0,
      outputTokens: data.usage?.completion_tokens || 0,
    };

    return {
      text,
      model,
      provider: 'openai',
      cost: this.estimateCost(usage, model),
      usage,
    };
  }

  /**
   * Execute a tool-enabled Responses API loop.
   *
   * @param {object} params
   * @param {string} params.instructions
   * @param {string|object[]} params.input
   * @param {object[]} params.tools
   * @param {Function} params.executeToolCall
   * @param {string|null} [params.previousResponseId]
   * @param {import('./base.js').ChatOptions & { maxToolRounds?: number }} [options]
   * @returns {Promise<import('./base.js').ChatResult & { responseId: string|null, toolCalls: object[] }>}
   */
  async respondWithTools(
    { instructions, input, tools, executeToolCall, previousResponseId = null },
    options = {},
  ) {
    const apiKey = options.apiKey || this.getApiKey();
    if (!apiKey) {
      throw new Error('OpenAI API key not set. Set OPENAI_API_KEY environment variable.');
    }
    if (typeof executeToolCall !== 'function') {
      throw new Error('OpenAI tool loop requires an executeToolCall handler.');
    }

    const model = this.resolveModel(options.model);
    const maxTokens = options.maxTokens || DEFAULT_MAX_TOKENS;
    const maxToolRounds = options.maxToolRounds ?? 10;
    const collectedToolCalls = [];
    const normalizedTools = normalizeResponsesTools(tools);
    let response = null;
    let currentInput = input;
    let currentPreviousResponseId = previousResponseId;

    for (let round = 0; round < maxToolRounds; round++) {
      const body = {
        model,
        input: currentInput,
        tools: normalizedTools,
        max_output_tokens: maxTokens,
      };

      if (instructions) {
        body.instructions = instructions;
      }

      if (currentPreviousResponseId) {
        body.previous_response_id = currentPreviousResponseId;
      }

      response = await this._createResponse(body, apiKey, options.signal);

      const toolCalls = (response.output || []).filter((item) => item?.type === 'function_call');
      if (toolCalls.length === 0) {
        const usage = normalizeResponsesUsage(response.usage);
        return {
          text: extractResponseText(response),
          model,
          provider: 'openai',
          cost: this.estimateCost(usage, model),
          usage,
          responseId: response.id || null,
          toolCalls: collectedToolCalls,
        };
      }

      const toolOutputs = [];
      for (const toolCall of toolCalls) {
        const execution = await executeToolCall(toolCall);
        collectedToolCalls.push(execution);
        if (execution?.outputMessage) {
          toolOutputs.push(execution.outputMessage);
        }
      }

      if (toolOutputs.length === 0) {
        throw new Error('OpenAI tool loop did not produce any function_call_output messages.');
      }

      currentInput = toolOutputs;
      currentPreviousResponseId = response.id || null;
    }

    throw new Error(`OpenAI tool loop exceeded ${maxToolRounds} rounds.`);
  }

  /**
   * Handle streaming response.
   * @private
   */
  async _handleStream(res, model, onPartialMessage) {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let fullText = '';
    let buffer = '';

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed || trimmed === 'data: [DONE]') continue;
          if (!trimmed.startsWith('data: ')) continue;

          try {
            const data = JSON.parse(trimmed.slice(6));
            const delta = data.choices?.[0]?.delta?.content;
            if (delta) {
              fullText += delta;
              if (onPartialMessage) {
                onPartialMessage({ content: delta, text: delta });
              }
            }
          } catch (err) {
            console.debug('[openai] Malformed SSE line:', err.message);
          }
        }
      }
    } finally {
      reader.releaseLock();
    }

    return {
      text: fullText,
      model,
      provider: 'openai',
      cost: null,
      usage: { inputTokens: 0, outputTokens: 0 },
    };
  }

  /**
   * Rough cost estimation.
   * @private
   */
  _estimateCost(model, usage) {
    // Approximate prices per 1M tokens (input/output)
    const prices = {
      'gpt-4o': { input: 2.5, output: 10 },
      'gpt-4': { input: 30, output: 60 },
      o1: { input: 15, output: 60 },
      'o1-mini': { input: 3, output: 12 },
    };

    const p = prices[model];
    if (!p) return null;

    return (usage.inputTokens * p.input + usage.outputTokens * p.output) / 1_000_000;
  }

  estimateCost(usage, modelOverride = null) {
    const resolvedModel = this.resolveModel(modelOverride);
    return this._estimateCost(resolvedModel, usage);
  }

  async _createResponse(body, apiKey, signal) {
    const res = await fetch(RESPONSES_API_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify(body),
      signal,
    });

    if (!res.ok) {
      const err = await res.text().catch(() => 'Unknown error');
      throw new Error(`OpenAI Responses API error ${res.status}: ${err}`);
    }

    return res.json();
  }
}
