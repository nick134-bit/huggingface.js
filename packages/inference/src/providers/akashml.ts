/**
 * See the registered mapping of HF model ID => Akash ML model ID here:
 *
 * https://huggingface.co/api/partners/akashml/models
 *
 * This is a publicly available mapping.
 *
 * If you want to try to run inference for a new model locally before it's registered on huggingface.co,
 * you can add it to the dictionary "HARDCODED_MODEL_ID_MAPPING" in consts.ts, for dev purposes.
 *
 * - If you work at Akash ML and want to update this mapping, please use the model mapping API we provide on huggingface.co
 * - If you're a community member and want to add a new supported HF model to Akash ML, please open an issue on the present repo
 * and we will tag Akash ML team members.
 *
 * Thanks!
 */
import type { ChatCompletionOutput, TextGenerationOutput } from "@huggingface/tasks";
import type { BodyParams } from "../types.js";
import { omit } from "../utils/omit.js";
import { BaseConversationalTask, BaseTextGenerationTask } from "./providerHelper.js";
import { InferenceClientProviderOutputError } from "../errors.js";

const AKASHML_API_BASE_URL = "https://api.akashml.com";

interface AkashMLTextGenerationOutput extends Omit<ChatCompletionOutput, "choices"> {
	choices: Array<{
		message: { content: string };
	}>;
}

export class AkashMLConversationalTask extends BaseConversationalTask {
	constructor() {
		super("akashml", AKASHML_API_BASE_URL);
	}

	override makeRoute(): string {
		return "integrations/huggingface/v1/chat/completions";
	}
}

export class AkashMLTextGenerationTask extends BaseTextGenerationTask {
	constructor() {
		super("akashml", AKASHML_API_BASE_URL);
	}

	override makeRoute(): string {
		return "integrations/huggingface/v1/chat/completions";
	}

	override preparePayload(params: BodyParams): Record<string, unknown> {
		const parameters = params.args.parameters as Record<string, unknown> | undefined;
		return {
			model: params.model,
			messages: [{ role: "user", content: params.args.inputs }],
			...omit(params.args, ["inputs", "parameters"]),
			...(parameters
				? {
						max_tokens: parameters.max_new_tokens,
						...omit(parameters, ["max_new_tokens"]),
					}
				: undefined),
		};
	}

	override async getResponse(response: AkashMLTextGenerationOutput): Promise<TextGenerationOutput> {
		if (
			typeof response === "object" &&
			"choices" in response &&
			Array.isArray(response?.choices) &&
			typeof response?.model === "string"
		) {
			const completion = response.choices[0];
			return {
				generated_text: completion.message.content,
			};
		}
		throw new InferenceClientProviderOutputError("Received malformed response from Akash ML text generation API");
	}
}
