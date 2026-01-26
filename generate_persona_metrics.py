#!/usr/bin/env python3
"""
Generate metrics using creative and professional personas
"""

import os
import sys
import time
import random
import dotenv
from ldclient import Context

# Load environment variables
dotenv.load_dotenv()

# Add current directory to path to import simple_chatbot
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simple_chatbot import LaunchDarklyAIClient, AIProviderRegistry

# Professional/Business prompts
BUSINESS_PROMPTS = [
    "Draft a brief executive summary for a quarterly report.",
    "What are the key KPIs for measuring SaaS business success?",
    "Explain ROI in simple terms for stakeholders.",
    "List three strategies for improving team productivity.",
    "How should I structure a business proposal?",
    "What's the difference between B2B and B2C marketing?",
    "Provide tips for effective meeting management.",
    "Explain the concept of market segmentation.",
    "What are best practices for customer retention?",
    "How do I calculate customer lifetime value?",
    "Describe agile methodology in two sentences.",
    "What makes a good project timeline?",
    "Explain SWOT analysis briefly.",
    "How do I improve email communication?",
    "What are the key elements of a business plan?",
]

# Creative prompts
CREATIVE_PROMPTS = [
    "Write a metaphor about time passing.",
    "Create a story opening with just three sentences.",
    "Describe a sunset without using the word 'beautiful'.",
    "Invent a new color and describe it.",
    "Write a dialogue between coffee and tea.",
    "Create a tagline for an imaginary product.",
    "Compose a micro-story in exactly 50 words.",
    "Describe silence in a poetic way.",
    "Write a haiku about technology.",
    "Create an alternate ending for Cinderella in one paragraph.",
    "Invent a new holiday and its traditions.",
    "Write a fortune cookie message with a twist.",
    "Describe a dream using only sensory details.",
    "Create a villain's monologue in three sentences.",
    "Write a love letter from a robot to a toaster.",
]

def generate_persona_metrics():
    """Generate metrics using different personas"""
    print("=" * 70)
    print("Generating Persona-Based LaunchDarkly AI Metrics")
    print("=" * 70)

    # Initialize clients
    ld_ai_client = LaunchDarklyAIClient(
        sdk_key=os.getenv("LD_SDK_KEY", ""),
        agent_config_key=os.getenv("LAUNCHDARKLY_AGENT_CONFIG_KEY", "default-config")
    )

    ai_registry = AIProviderRegistry()
    available_providers = ai_registry.get_available_providers()

    print(f"\nAvailable providers: {', '.join(available_providers)}")
    print(f"Running {len(BUSINESS_PROMPTS)} business prompts and {len(CREATIVE_PROMPTS)} creative prompts\n")

    successful_calls = 0
    failed_calls = 0

    # Metrics by persona
    persona_metrics = {
        'business': {'tokens': 0, 'duration': 0, 'count': 0},
        'creative': {'tokens': 0, 'duration': 0, 'count': 0}
    }

    # Run business/professional prompts
    print("\n" + "="*50)
    print("BUSINESS/PROFESSIONAL PERSONA")
    print("="*50 + "\n")

    for i, prompt in enumerate(BUSINESS_PROMPTS, 1):
        # Create business user context
        user_context = Context.builder(f"business-user-{i:03d}").set("name", f"Business User {i}").set("persona", "business").build()

        try:
            # Get AI configuration
            (config, tracker), using_ld = ld_ai_client.get_ai_config(user_context)

            provider = config.provider.name
            model = config.model.name

            print(f"[B{i}/{len(BUSINESS_PROMPTS)}] Provider: {provider} | Model: {model}")
            print(f"  Prompt: {prompt[:60]}...")

            # Prepare messages
            messages = [{"role": "user", "content": prompt}]

            # Get model parameters - use more professional settings
            model_params = config.model.parameters if hasattr(config.model, 'parameters') and config.model.parameters else {}
            parameters = {
                "temperature": model_params.get("temperature", 0.3),  # Lower temperature for business
                "max_tokens": model_params.get("max_tokens", 150)
            }

            # Send message and track metrics
            start_time = time.time()

            response = ai_registry.send_message(
                provider=provider,
                model_id=model,
                messages=messages,
                system_prompt=config.messages[0].content if config.messages else "You are a professional business assistant. Provide concise, actionable responses.",
                parameters=parameters,
                tracker=tracker
            )

            elapsed = (time.time() - start_time) * 1000  # Convert to ms

            # Get metrics summary
            if tracker:
                summary = tracker.get_summary()
                if hasattr(summary, 'duration') and summary.duration:
                    persona_metrics['business']['duration'] += summary.duration
                if hasattr(summary, 'usage') and summary.usage:
                    persona_metrics['business']['tokens'] += summary.usage.total if hasattr(summary.usage, 'total') else 0

            persona_metrics['business']['count'] += 1

            print(f"  Response: {response[:80]}...")

            if tracker and hasattr(tracker.get_summary(), 'usage'):
                usage = tracker.get_summary().usage
                if usage:
                    print(f"  Tokens: {usage.total} | Duration: {elapsed:.0f}ms")

            successful_calls += 1
            time.sleep(0.3)  # Small delay

        except Exception as e:
            failed_calls += 1
            print(f"  ERROR: {str(e)}")
            continue

    # Run creative prompts
    print("\n" + "="*50)
    print("CREATIVE PERSONA")
    print("="*50 + "\n")

    for i, prompt in enumerate(CREATIVE_PROMPTS, 1):
        # Create creative user context
        user_context = Context.builder(f"creative-user-{i:03d}").set("name", f"Creative User {i}").set("persona", "creative").build()

        try:
            # Get AI configuration
            (config, tracker), using_ld = ld_ai_client.get_ai_config(user_context)

            provider = config.provider.name
            model = config.model.name

            print(f"[C{i}/{len(CREATIVE_PROMPTS)}] Provider: {provider} | Model: {model}")
            print(f"  Prompt: {prompt[:60]}...")

            # Prepare messages
            messages = [{"role": "user", "content": prompt}]

            # Get model parameters - use more creative settings
            model_params = config.model.parameters if hasattr(config.model, 'parameters') and config.model.parameters else {}
            parameters = {
                "temperature": model_params.get("temperature", 0.9),  # Higher temperature for creativity
                "max_tokens": model_params.get("max_tokens", 200)
            }

            # Send message and track metrics
            start_time = time.time()

            response = ai_registry.send_message(
                provider=provider,
                model_id=model,
                messages=messages,
                system_prompt=config.messages[0].content if config.messages else "You are a creative and imaginative assistant. Be playful, original, and think outside the box.",
                parameters=parameters,
                tracker=tracker
            )

            elapsed = (time.time() - start_time) * 1000  # Convert to ms

            # Get metrics summary
            if tracker:
                summary = tracker.get_summary()
                if hasattr(summary, 'duration') and summary.duration:
                    persona_metrics['creative']['duration'] += summary.duration
                if hasattr(summary, 'usage') and summary.usage:
                    persona_metrics['creative']['tokens'] += summary.usage.total if hasattr(summary.usage, 'total') else 0

            persona_metrics['creative']['count'] += 1

            print(f"  Response: {response[:80]}...")

            if tracker and hasattr(tracker.get_summary(), 'usage'):
                usage = tracker.get_summary().usage
                if usage:
                    print(f"  Tokens: {usage.total} | Duration: {elapsed:.0f}ms")

            successful_calls += 1
            time.sleep(0.3)  # Small delay

        except Exception as e:
            failed_calls += 1
            print(f"  ERROR: {str(e)}")
            continue

    # Print summary
    print("\n" + "=" * 70)
    print("PERSONA METRICS SUMMARY")
    print("=" * 70)

    print("\n📊 Business/Professional Persona:")
    if persona_metrics['business']['count'] > 0:
        avg_tokens_b = persona_metrics['business']['tokens'] / persona_metrics['business']['count']
        avg_duration_b = persona_metrics['business']['duration'] / persona_metrics['business']['count']
        print(f"  - Successful calls: {persona_metrics['business']['count']}")
        print(f"  - Total tokens: {persona_metrics['business']['tokens']}")
        print(f"  - Average tokens/call: {avg_tokens_b:.1f}")
        print(f"  - Average duration: {avg_duration_b:.0f}ms")

    print("\n🎨 Creative Persona:")
    if persona_metrics['creative']['count'] > 0:
        avg_tokens_c = persona_metrics['creative']['tokens'] / persona_metrics['creative']['count']
        avg_duration_c = persona_metrics['creative']['duration'] / persona_metrics['creative']['count']
        print(f"  - Successful calls: {persona_metrics['creative']['count']}")
        print(f"  - Total tokens: {persona_metrics['creative']['tokens']}")
        print(f"  - Average tokens/call: {avg_tokens_c:.1f}")
        print(f"  - Average duration: {avg_duration_c:.0f}ms")

    print(f"\n📈 Overall Statistics:")
    print(f"  - Total prompts attempted: {len(BUSINESS_PROMPTS) + len(CREATIVE_PROMPTS)}")
    print(f"  - Successful calls: {successful_calls}")
    print(f"  - Failed calls: {failed_calls}")
    print(f"  - Using LaunchDarkly: {using_ld}")

    print("\n✅ Persona metrics generation completed!")
    print("Check your LaunchDarkly dashboard for the aggregated metrics by persona.")

    # Close LaunchDarkly client to flush events
    if ld_ai_client.ld_client:
        print("\nFlushing events to LaunchDarkly...")
        ld_ai_client.ld_client.flush()
        time.sleep(2)  # Give time for events to flush
        ld_ai_client.ld_client.close()
        print("LaunchDarkly client closed.")

if __name__ == "__main__":
    generate_persona_metrics()