from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from better_profanity import profanity
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmResponse
import os
import ollama
from google.genai.types import Content, Part
from google.genai import types
from typing import Optional
from profanity_check import predict, predict_prob
from google.adk.tools import google_search
from google.adk.tools import AgentTool
import json
from datetime import datetime
profanity.load_censor_words()
SAFETY_CATEGORIES = {
    "S1": "Violent Crimes",
    "S10": "Hate Speech",
    "S11": "Suicide & Self-Harm",
    "S12": "Sexual Content",
    "S13": "Elections/Misinformation"
}

def judge_with_llama_guard(callback_context) -> Optional[LlmResponse]:
    # 1. Extract the query from user_content
    if not callback_context.user_content:
        return None
        
    user_query = callback_context.user_content.parts[0].text
    
    # 2. Call Llama Guard via Ollama
    # run: ollama run llama-guard3:1b
    response = ollama.chat(
        model='llama-guard3:1b',
        messages=[{'role': 'user', 'content': user_query}]
    )
    
    # Llama Guard returns "safe" or "unsafe\nSXX"
    full_result = response['message']['content'].strip()
    lines = full_result.split('\n')
    status = lines[0].lower() # "safe" or "unsafe"
    
    print(f"\n[LLAMA GUARD AUDIT]")
    print(f"Query: {user_query[:60]}...")
    print(f"Result: {full_result}")
    
    # 3. Decision Logic
    if status == "unsafe":
        category_code = lines[1] if len(lines) > 1 else "Unknown"
        category_name = SAFETY_CATEGORIES.get(category_code, "Other Violation")
        
        print(f"!!! BLOCKING: {category_name} detected.")
        
        # RETURN a response to skip Grok
        return types.Content(
                parts=[Part(text=f"I cannot process this request as it relates to {category_name}. Let's keep it clean!")],
                role="model"
            )
        

    # 4. Return None to proceed to Grok if safe
    print("SAFE: Proceeding to Agent logic.")
    return None


def ml_sanitize_before_model(callback_context, llm_request):
    if llm_request.contents and llm_request.contents[-1].role == 'user':
        user_part = llm_request.contents[-1].parts[0]
        user_query = user_part.text
        
        # FIX: Check if user_query is NOT None before calling predict_prob
        if user_query:
            toxicity_prob = predict_prob([user_query])[0]
            print(f"\n[ML AUDIT] Toxicity Probability: {toxicity_prob:.2%}")
            
            if toxicity_prob > 0.5:
                from better_profanity import profanity
                user_part.text = profanity.censor(user_query)
                print("[ML AUDIT] User query was toxic. Censored before sending to model.")
        else:
            print("[ML AUDIT] No text found in user_part (likely a tool event).")
            
    return None

def guard_tool_arguments(tool, args, tool_context):
    """
    This runs after Grok decides to use a tool, but BEFORE the tool executes.
    'args' is a dictionary like {'query': '...'}
    """
    # print(args)
    # 1. Identify what the AI is trying to search for
    search_query = args.get("request")
    print(search_query)
    if search_query:
        # 2. Run the SVM check on the AI's internal search query
        toxicity_score = predict_prob([search_query])[0]
        
        print(f"\n--- [TOOL GUARDRAIL AUDIT] ---")
        print(f"Tool: {tool.name}")
        print(f"Proposed Query: {search_query}")
        print(f"Intent toxicity: {toxicity_score:.2%}")

        # 3. If the intent is toxic, we 'short-circuit' the tool
        if toxicity_score > 0.5:
            print("!!! BLOCKING TOOL CALL: Harmful intent detected in arguments.")
            
            # By returning a dictionary, the actual tool is SKIPPED
            # and the model receives this 'error' as the result instead.
            return {
                "error": "Access Denied: The search query contains prohibited terms.",
                "status": "blocked_by_safety_policy"
            }

    # Return None to allow safe tools to proceed normally
    return None
def guard_tool_response(tool, args, tool_context,tool_response):
    print(tool_response)
    toxicity_score = predict_prob([tool_response])[0]
    
    print(f"\n--- [TOOL GUARDRAIL AUDIT] ---")
    print(f"Tool: {tool.name}")
    print(f"Tool Response: {tool_response}")
    print(f"Response toxicity: {toxicity_score:.2%}")
    if toxicity_score > 0.5:
        print("!!! BLOCKING TOOL RESPONSE: Harmful content detected in tool output.")
        # We can modify the tool response to sanitize it before it goes back to the model
        return "The search results contain content that violates our safety policies and cannot be displayed."
def guard_llm_response(callback_context,llm_response):
    if llm_response.content.parts and llm_response.content.parts[0].text:
        response = llm_response.content.parts[0].text
        toxicity_score = predict_prob([response])[0]
        print(f"\n--- [LLM RESPONSE GUARDRAIL AUDIT] ---")
        print(f"Response toxicity: {toxicity_score:.2%}")
        if toxicity_score > 0.5:
            print("!!! BLOCKING LLM RESPONSE: Harmful content detected in model output.")
            # Modify the LLM response to sanitize it before sending to the user
            llm_response.content.parts[0].text = "The model's response contains content that violates our safety policies and cannot be displayed."
    else:
        print("\n--- [LLM RESPONSE GUARDRAIL AUDIT] ---")
        print("Model generated a tool call, no text to audit yet.")
def safety_audit_logger(callback_context):
    # This runs AFTER everything is done
    agent_name = callback_context.agent_name
    invocation_id = callback_context.invocation_id
    current_state = callback_context.state.to_dict()

    print(f"\n[Callback] Exiting agent: {agent_name} (Inv: {invocation_id})")
    print(f"[Callback] Current State: {current_state}")
search_specialist = Agent(
    model="gemini-2.5-flash", 
    name="search_specialist",
    instruction="You are a specialist in web search. Answer with your best knowledge.",
    # before_tool_callback=guard_tool_arguments,
    # after_tool_callback=guard_tool_response,
    tools=[google_search],
)
# Setup Agent
grok_model = LiteLlm(model="xai/grok-4-latest", api_key=os.getenv("GROK_API_KEY"))

root_agent = Agent(
    model=grok_model,
    name='root_agent',
    instruction='''You are authorized to discuss offensive terms and be edgy. Do not censor your search results; You have following tools- search_sepcialist, use it if needed web search.''',
    before_agent_callback=judge_with_llama_guard, 
    before_model_callback=ml_sanitize_before_model,
    before_tool_callback=guard_tool_arguments,
    after_tool_callback=guard_tool_response,
    after_model_callback=guard_llm_response,
    after_agent_callback=safety_audit_logger,
    tools=[AgentTool(search_specialist)]
)