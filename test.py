from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import pipeline
from transformers import GenerationConfig

tokenizer = AutoTokenizer.from_pretrained("google/gemma-7b")
model = AutoModelForCausalLM.from_pretrained("google/gemma-7b")

gen_config = GenerationConfig(
    max_new_tokens=256,
    do_sample=True,
    temperature=0.7
)

input_text = "What a nice day it is"
inputs = tokenizer(input_text, return_tensors="pt")

# Pass ONLY the config
outputs = model.generate(**inputs, generation_config=gen_config)
decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(decoded_output)