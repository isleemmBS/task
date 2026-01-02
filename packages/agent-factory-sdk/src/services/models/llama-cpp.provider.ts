import { LanguageModel } from 'ai';

type ModelProvider = {
  resolveModel: (modelName: string) => LanguageModel;
};

type LlamaCppProviderOptions = {
  baseUrl: string;
  defaultModel: string;
};

export function createLlamaCppModelProvider(
  providerOptions: LlamaCppProviderOptions,
): ModelProvider {
  return {
    resolveModel(modelName: string): LanguageModel {
      const modelId = modelName || providerOptions.defaultModel;

      const llamaCppModel: LanguageModel = {
        specificationVersion: 'v2',
        provider: 'llama.cpp',
        modelId,
        defaultObjectGenerationMode: 'json',
        supportedUrls: {},

        async doGenerate(options: any): Promise<any> {
          const temperature = options.temperature ?? 0.2;
          const maxTokens = 128;

          // 🔹 OPTIONAL BUT RECOMMENDED:
          // Reduce prompt size for small models like TinyLlama
          const messages = Array.isArray(options.prompt)
            ? options.prompt.slice(-1)
            : options.prompt;

          const response = await fetch(
            `${providerOptions.baseUrl}/v1/chat/completions`,
            {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                model: modelId,
                messages,
                temperature,
                max_tokens: maxTokens,
                stream: false,
              }),
            },
          );

          if (!response.ok) {
            const errorText = await response.text();
            throw new Error(
              `Llama.cpp HTTP ${response.status}: ${errorText}`,
            );
          }

          const data = await response.json();
          const generatedText =
            data.choices?.[0]?.message?.content ?? '';

          
          console.log('\n================ LLM OUTPUT =================');
          console.log(generatedText);
          console.log('============================================\n');

          return {
            text: generatedText.trim(),
            finishReason: data.choices?.[0]?.finish_reason ?? 'stop',
            usage: {
              promptTokens: data.usage?.prompt_tokens ?? 0,
              completionTokens: data.usage?.completion_tokens ?? 0,
            },
            rawCall: {
              rawPrompt: messages,
              rawSettings: { temperature, maxTokens },
            },
          };
        },

        async doStream(_options: any): Promise<any> {
          throw new Error(
            'Streaming is not implemented for llama.cpp provider',
          );
        },
      } as LanguageModel;

      return llamaCppModel;
    },
  };
}
