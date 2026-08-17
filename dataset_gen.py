import json
import random

def generate_synthetic_data():
    """
    Generates a synthetic dataset for training and evaluating the LLM.
    Returns:
        train_data: List of dicts, each with 'input_text' and 'target_text'
        val_data: List of dicts, each with 'input_text' and 'target_text'
    """
    # Define primary mappings from gloss & intent to natural sentences
    templates = [
        # Single glosses
        {"gloss": "hello", "intent": "statement/emotion", "targets": ["Hello!", "Hello there!", "Hi!", "Hi there!"]},
        {"gloss": "how are you", "intent": "question", "targets": ["How are you?", "How are you doing?", "How is it going?"]},
        {"gloss": "please help", "intent": "command", "targets": ["Please help me.", "Can you please help me?", "Help me, please."]},
        {"gloss": "thank you", "intent": "statement/emotion", "targets": ["Thank you!", "Thank you very much.", "Thanks!"]},
        {"gloss": "where is the bathroom", "intent": "question", "targets": ["Where is the bathroom?", "Excuse me, where is the bathroom?", "Where is the restroom?"]},
        {"gloss": "stop", "intent": "command", "targets": ["Stop.", "Please stop.", "Stop right there."]},
        
        # Combinations
        {"gloss": "hello how are you", "intent": "question", "targets": ["Hello, how are you?", "Hi, how are you doing?", "Hello! How is it going?"]},
        {"gloss": "hello thank you", "intent": "statement/emotion", "targets": ["Hello, thank you!", "Hi, thank you very much.", "Hello, thanks!"]},
        {"gloss": "please help stop", "intent": "command", "targets": ["Please help, stop!", "Help me, please stop!"]},
        {"gloss": "thank you how are you", "intent": "question", "targets": ["Thank you. How are you?", "Thanks! How are you doing?"]},
        {"gloss": "hello please help", "intent": "command", "targets": ["Hello, please help me.", "Hi, can you please help me?"]}
    ]
    
    # Noise variations for simulating classifier errors (noisy inputs)
    noise_variations = {
        "hello": ["hello", "helo", "helloo", "hi"],
        "how are you": ["how are you", "how are", "how r u", "how you"],
        "please help": ["please help", "please help me", "plese help", "help", "please hep"],
        "thank you": ["thank you", "thank u", "thx", "thanks", "thankyo"],
        "where is the bathroom": ["where is the bathroom", "where bathroom", "were is bathroom", "bathroom"],
        "stop": ["stop", "stp", "sop", "please stop"]
    }
    
    data = []
    
    # 1. Generate standard examples with variations
    for temp in templates:
        gloss = temp["gloss"]
        intent = temp["intent"]
        for target in temp["targets"]:
            # Standard input
            inp = f"Convert this gloss sequence to natural {intent} sentence: {gloss}"
            data.append({"input_text": inp, "target_text": target})
            
            # Add variations with slight noise or other combinations
            parts = gloss.split()
            # If multi-word, we can try using noise variations for parts
            for _ in range(5): # Generate 5 noisy variants per target
                noisy_parts = []
                for p in parts:
                    # Find if part matches a key or subkey in noise_variations
                    matched = False
                    for key, variants in noise_variations.items():
                        if key == p or p in key.split():
                            noisy_parts.append(random.choice(variants))
                            matched = True
                            break
                    if not matched:
                        noisy_parts.append(p)
                noisy_gloss = " ".join(noisy_parts)
                inp_noisy = f"Convert this gloss sequence to natural {intent} sentence: {noisy_gloss}"
                data.append({"input_text": inp_noisy, "target_text": target})
                
    # 2. Add some random combinations of 2 different glosses
    keys = list(noise_variations.keys())
    for _ in range(150):
        g1 = random.choice(keys)
        g2 = random.choice(keys)
        if g1 != g2:
            # Pick a target from one or combination
            t1 = random.choice([t["targets"][0] for t in templates if t["gloss"] == g1])
            t2 = random.choice([t["targets"][0] for t in templates if t["gloss"] == g2])
            
            # Remove punctuation for merging
            t1_clean = t1.strip(".!?")
            t2_clean = t2.strip(".!?")
            
            # Determine combined intent (usually command if one is a command, else question, else statement)
            intent1 = next(t["intent"] for t in templates if t["gloss"] == g1)
            intent2 = next(t["intent"] for t in templates if t["gloss"] == g2)
            
            if "command" in [intent1, intent2]:
                intent = "command"
                target = f"{t1_clean}, {t2.lower()}"
            elif "question" in [intent1, intent2]:
                intent = "question"
                target = f"{t1_clean}. {t2}" if intent1 != "question" else f"{t1_clean}, {t2.lower()}"
            else:
                intent = "statement/emotion"
                target = f"{t1_clean} and {t2.lower()}"
                
            # Randomly select a noisy representation
            n1 = random.choice(noise_variations[g1])
            n2 = random.choice(noise_variations[g2])
            
            inp = f"Convert this gloss sequence to natural {intent} sentence: {n1} {n2}"
            data.append({"input_text": inp, "target_text": target})

    # Shuffle and split into Train (80%) and Val (20%)
    random.seed(42)
    random.shuffle(data)
    
    split = int(len(data) * 0.8)
    train_data = data[:split]
    val_data = data[split:]
    
    print(f"Generated {len(data)} total samples ({len(train_data)} train, {len(val_data)} validation).")
    return train_data, val_data

if __name__ == "__main__":
    train, val = generate_synthetic_data()
    print("Example training item:")
    print(f"Input:  {train[0]['input_text']}")
    print(f"Target: {train[0]['target_text']}")
