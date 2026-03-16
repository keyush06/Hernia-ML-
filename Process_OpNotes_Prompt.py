#!/usr/bin/env python
# coding: utf-8

# In[2]:


# from langchain.chat_models import ChatOpenAI
# import os
# from dotenv import load_dotenv

# load_dotenv()
# print(f"{'OPENAI_API_KEY' in os.environ}")
# print(os.getenv("OPENAI_API_KEY"))

# llm = ChatOpenAI(model="gpt-4.1-mini")
# print(llm.invoke("Hello from project key"))


# In[24]:


# --- 1. Set Up ---
import os, json, re, datetime, yaml
import openai
from pathlib import Path
from dotenv import load_dotenv
import pprint
import pandas as pd

from langchain.chains import SequentialChain, LLMChain
from langchain.prompts import PromptTemplate
from langchain.chat_models import ChatOpenAI
from langchain.memory import SimpleMemory

from autoredacted_dataloader import AutoRedactedLoader

# --- Load environment variables and config ---
load_dotenv()
api_key = os.environ.get("OPENAI_API_KEY")
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

# --- Metadata and model info ---
now = datetime.datetime.now().strftime(config["datetime_format"])
model = config["models"]["trying_gpt_5"]  # "default" or "experimental" or "mini" or "nano" || keyush: I tried
experiment = config["experiment_name"]

# --- Parameters selection ---
specialty_key = "esophagus-stomach-manual" # or "crs"
dataset_key = "manual_redacted"   # or "auto_redacted"
subset_key = "gtts"             # or "full" (only exists for auto_redacted)

# --- Auto-run data preprocessing if needed ---
# if dataset_key == "auto_redacted":
#     AutoRedactedLoader().run()

# --- Construct output directory ---
base_output = Path(config["specialty"][specialty_key]["datasets"][dataset_key][subset_key]["output"])
output_dir = base_output / model / experiment
output_dir.mkdir(parents=True, exist_ok=True)

# --- Set input directory ---
input_dir = Path(config["specialty"][specialty_key]["datasets"][dataset_key][subset_key]["input"])

# --- Save run metadata ---
run_metadata = {
    "specialty": specialty_key,
    "dataset": dataset_key,
    "subset": subset_key,
    "model": model,
    "experiment": experiment,
    "temperature": 0,
    "datetime": now
}
with open(output_dir / "run.json", "w") as f:
    json.dump(run_metadata, f, indent=2)

# --- Save session info --- #
session_info = {
    "output_dir": str(output_dir),
    "dataset_key": dataset_key,
    "subset_key": subset_key,
    "experiment": experiment,
    "model": model
}

with open("last_run.json", "w") as f:
    json.dump(session_info, f, indent=2)

# --- Instantiate LLM ---
# llm = ChatOpenAI(model=model, temperature=0, api_key=api_key)
llm = ChatOpenAI(model=model, temperature=1, api_key=api_key)


# --- Confirm paths ---
print("✅ INPUT DIR :", input_dir)
print("✅ OUTPUT DIR:", output_dir)
print("🧠  Model     :", model)
print("🧪 Experiment :", experiment)


# In[4]:


# test that the key works
try:
    llm.invoke("Hello, world!")
    print("✅ OpenAI API key is valid.")
except Exception as e:
    print("❌ OpenAI API key is invalid or there was an error:", e)
    exit(1)


# In[21]:


## Clean output
def try_parse_json_snippet(text):
    """Extracts and parses the first JSON object found in a string."""
    try:
        json_str = re.search(r'\{.*?\}(?=\s*(\n|$))', text, re.DOTALL).group(0)
        return json.loads(json_str)
    except Exception:
        return {}

def flatten_annotations(raw_dict):
    """Returns a flat JSON-ready dict with all annotation fields merged."""
    clean = {"pid": raw_dict.get("pid")}
    for key, value in raw_dict.items():
        if key in ["pid", "note", "general_prompt"]:
            continue
        if isinstance(value, str):
            parsed = try_parse_json_snippet(value)
            if parsed:
                clean.update(parsed)
            else:
                clean[key] = value  # fallback: raw string
    return clean


# In[5]:

# NOTE: Prompt contents redacted for public release due to PHI and confidentiality agreement.
# The full prompts are not included in this file. See README for details.

intro_prompt = ""  # [REDACTED]

## GENERAL PROMPT:
general_prompt = ""  # [REDACTED]

format_prompt = ""  # [REDACTED]

intention_prompt = ""  # [REDACTED]

surgical_approach_definitions = ""  # [REDACTED]

surgical_approach_prompt = ""  # [REDACTED]

incision_definitions = ""  # [REDACTED]

incision_type_prompt = ""  # [REDACTED]

incision_extension_prompt = ""  # [REDACTED]

ostomy_prompt = ""  # [REDACTED]

closed_prompt = ""  # [REDACTED]

all_sutures_prompt = ""  # [REDACTED]


# In[13]:


prompt_template = PromptTemplate(
    input_variables=["key_layer_words"],
    template=""  # [REDACTED]
)


# In[14]:


port_closure_prompt = ""  # [REDACTED]

port_fascia_prompt = ""  # [REDACTED]

port_subcutaneous_prompt = ""  # [REDACTED]

port_skin_prompt = ""  # [REDACTED]

port_validation_prompt = ""  # [REDACTED]


# In[16]:


# Prepare memory with reusable shared context
# clear memory if it exists
memory = SimpleMemory(memories={
    "general_prompt": general_prompt,
    "format_prompt": format_prompt,
    "surgical_approach_definitions": surgical_approach_definitions,
    "incision_definitions": incision_definitions,
    "incision_extension_prompt": incision_extension_prompt,
    "surgical_approach_prompt": surgical_approach_prompt,
    "incision_type_prompt": incision_type_prompt,
    "ostomy_prompt": ostomy_prompt,
    "closed_prompt": closed_prompt,
    "all_sutures_prompt": all_sutures_prompt,
    "port_closure_prompt": port_closure_prompt,
    "port_fascia_prompt": port_fascia_prompt,
    "port_subcutaneous_prompt": port_subcutaneous_prompt,
    "port_skin_prompt": port_skin_prompt,
    "intention_prompt": intention_prompt,
    "prompt_template": prompt_template

})


# In[17]:


# Prompt templates
intention_template = PromptTemplate(
    input_variables=["note"],
    template="{intention_prompt}\n\n{note}"
)

surgical_approach_template = PromptTemplate(
    input_variables=[
        "intention",
        "intention_supporting_text"
    ],
    template="{note}\n{general_prompt}\n{surgical_approach_definitions}\n{surgical_approach_prompt}\n{format_prompt}"
)


incision_type_template = PromptTemplate(
    input_variables=[],  # only the dynamic variable(s)
    template="{note}\n{general_prompt}\n{incision_definitions}\n{incision_type_prompt}\n{format_prompt}"
)

incision_extension_template = PromptTemplate(
    input_variables=[],
    template="{general_prompt}\n{incision_extension_prompt}\n{format_prompt}\n{note}\n{surgical_approach}\n{incision_type}\n{incision_type_text}"
)


ostomy_template = PromptTemplate(
    input_variables=[],  # leave empty if all fields are in memory
    template="{general_prompt}\n{ostomy_prompt}\n{format_prompt}\n{note}"
)

closed_template = PromptTemplate(
    input_variables=[],  # leave empty if all are provided in memory
    template="{general_prompt}\n{closed_prompt}\n{format_prompt}\n{note}\n{surgical_approach}\n{incision_type}"
)


all_sutures_template = PromptTemplate(
    input_variables=[],  # No input variables needed if all values are in memory
    template="{all_sutures_prompt}\n{format_prompt}\n{closed_supporting_text}\n{closed}\n{surgical_approach}\n{incision_type}\n{surgical_approach_definitions}\n{incision_definitions}"
)


fascia_1_template = PromptTemplate(
    input_variables=[],  # no dynamic input needed
    template="{general_prompt}\n{fascia_1_prompt}\n{format_prompt}\n{closed_supporting_text}\n{closed}\n{surgical_approach}\n{surgical_approach_definitions}\n{all_sutures}"
)

# Memory-optimized PromptTemplates (assumes all variables are set in memory)

fascia_2_template = PromptTemplate(
    input_variables=[],
    template=(
        "{general_prompt}\n{fascia_2_prompt}\n{format_prompt}\n"
        "{closed_supporting_text}\n{closed}\n{surgical_approach}\n"
        "{surgical_approach_definitions}\n{fascia_1_suture_size}\n"
        "{fascia_1_suture_type}\n{fascia_1_suture_pattern}\n"
        "{all_sutures}\n{note}"
    )
)

subcutaneous_template = PromptTemplate(
    input_variables=[],
    template=(
        "{general_prompt}\n{subcutaneous_prompt}\n{format_prompt}\n"
        "{closed_supporting_text}\n{closed}\n{surgical_approach}\n"
        "{surgical_approach_definitions}\n{fascia_1_suture_size}\n"
        "{fascia_1_suture_type}\n{fascia_1_suture_pattern}\n"
        "{fascia_2_suture_size}\n{fascia_2_suture_type}\n"
        "{fascia_2_suture_pattern}\n{all_sutures}\n{total_sutures}"
    )
)

skin_template = PromptTemplate(
    input_variables=[],
    template=(
        "{general_prompt}\n{skin_prompt}\n{format_prompt}\n"
        "{closed_supporting_text}\n{closed}\n{surgical_approach}\n"
        "{surgical_approach_definitions}\n{fascia_1_suture_size}\n"
        "{fascia_1_suture_type}\n{fascia_1_suture_pattern}\n"
        "{fascia_2_suture_size}\n{fascia_2_suture_type}\n"
        "{fascia_2_suture_pattern}\n{subcutaneous_suture_size}\n"
        "{subcutaneous_suture_type}\n{subcutaneous_suture_pattern}\n"
        "{all_sutures}\n{total_sutures}"
    )
)

validation_template = PromptTemplate(
    input_variables=[],
    template=(
        "{validation_prompt}\n{format_prompt}\n"
        "{all_sutures}\n{key_layer_words}\n{surgical_approach}\n"
        "{incision_type}\n{surgical_approach_definitions}\n{incision_definitions}\n"
        "{closed_supporting_text}\n{fascia_1_suture_pattern}\n"
        "{fascia_1_suture_size}\n{fascia_1_suture_type}\n"
        "{fascia_2_suture_pattern}\n{fascia_2_suture_size}\n"
        "{fascia_2_suture_type}\n{subcutaneous_suture_pattern}\n"
        "{subcutaneous_suture_size}\n{subcutaneous_suture_type}\n"
        "{skin_suture_pattern}\n{skin_suture_size}\n{skin_suture_type}\n"
        "{port_fascia_suture_size}\n"
        "{port_fascia_suture_type}\n"
        "{port_subcutaneous_suture_size}\n"
        "{port_subcutaneous_suture_type}\n"
        "{port_skin_suture_size}\n"
    )
)

port_closure_template = PromptTemplate(
    input_variables=[],
    template=(
        "{general_prompt}\n{port_closure_prompt}\n{format_prompt}\n"
        "{note}\n{surgical_approach}\n{incision_type}\n{closed}\n"
        "{surgical_approach_definitions}\n{incision_definitions}"
    )
)

port_fascia_template = PromptTemplate(
    input_variables=[],
    template=(
        "{general_prompt}\n{port_fascia_prompt}\n{format_prompt}\n"
        "{port_site_closure_text}\n{all_port_sutures}\n"
        "{surgical_approach}\n{incision_type}\n"
        "{surgical_approach_definitions}\n{incision_definitions}\n"
        "{skin_suture_size}\n{skin_suture_type}\n"
        "{port_key_layer_words}"
    )
)

port_subcutaneous_template = PromptTemplate(
    input_variables=[],
    template=(
        "{general_prompt}\n{port_subcutaneous_prompt}\n{format_prompt}\n"
        "{port_site_closure_text}\n{all_port_sutures}\n"
        "{surgical_approach}\n{incision_type}\n"
        "{surgical_approach_definitions}\n{incision_definitions}\n"
        "{skin_suture_size}\n{skin_suture_type}\n"
        "{port_key_layer_words}"
    )
)

port_skin_template = PromptTemplate(
    input_variables=[],
    template=(
        "{general_prompt}\n{port_skin_prompt}\n{format_prompt}\n"
        "{port_site_closure_text}\n{all_port_sutures}\n"
        "{surgical_approach}\n{incision_type}\n"
        "{surgical_approach_definitions}\n{incision_definitions}\n"
        "{skin_suture_size}\n{skin_suture_type}\n"
        "{port_key_layer_words}"
    )
)

secondary_validation_template = PromptTemplate(
    input_variables=[],
    template=(
        "{secondary_validation_prompt}\n{format_prompt}\n"
    )
)

# Chains

intention_chain = LLMChain(
    llm=llm,
    prompt=intention_template,
    output_key="intention_dict",
    memory=memory
)

surgical_approach_chain = LLMChain(
    llm=llm,
    prompt=surgical_approach_template,
    output_key="surgical_approach_dict",
    memory=memory
)

incision_type_chain = LLMChain(
    llm=llm,
    prompt=incision_type_template,
    output_key="incision_type_dict",
    memory=memory
)

incision_extension_chain = LLMChain(
    llm=llm,
    prompt=incision_extension_template,
    output_key="incision_extension_dict",
    memory=memory
)

ostomy_chain = LLMChain(
    llm=llm,
    prompt=ostomy_template,
    output_key="ostomy_dict",
    memory=memory
)

closed_chain = LLMChain(
    llm=llm,
    prompt=closed_template,
    output_key="closed_dict",
    memory=memory
)


all_sutures_chain = LLMChain(
    llm=llm,
    prompt=all_sutures_template,
    output_key="all_sutures_dict",
    memory=memory
)

fascia_1_chain = LLMChain(
    llm=llm,
    prompt=fascia_1_template,
    output_key="fascia_1_dict",
    memory=memory
)

fascia_2_chain = LLMChain(
    llm=llm,
    prompt=fascia_2_template,
    output_key="fascia_2_dict",
    memory=memory
)

subcutaneous_chain = LLMChain(
    llm=llm,
    prompt=subcutaneous_template,
    output_key="subcutaneous_dict",
    memory=memory
)

skin_chain = LLMChain(
    llm=llm,
    prompt=skin_template,
    output_key="skin_dict",
    memory=memory
)

validation_chain = LLMChain(
    llm=llm,
    prompt=validation_template,
    output_key="validation_dict",
    memory=memory
)

port_closure_chain = LLMChain(
    llm=llm,
    prompt=port_closure_template,
    output_key="port_closure_dict",
    memory=memory
)
port_fascia_chain = LLMChain(
    llm=llm,
    prompt=port_fascia_template,
    output_key="port_fascia_dict",
    memory=memory
)
port_subcutaneous_chain = LLMChain(
    llm=llm,
    prompt=port_subcutaneous_template,
    output_key="port_subcutaneous_dict",
    memory=memory
)
port_skin_chain = LLMChain(
    llm=llm,
    prompt=port_skin_template,
    output_key="port_skin_dict",
    memory=memory
)

secondary_validation_chain = LLMChain(
    llm=llm,
    prompt=secondary_validation_template,
    output_key="secondary_validation_dict",
    memory=memory
)


# In[18]:


def process_note():

    intention = intention_chain.invoke({})
    intention_json = flatten_annotations(intention)

    memory.memories["intention"] = intention_json["intention"]
    memory.memories["intention_supporting_text"] = intention_json["intention_supporting_text"]
    # Run the first chain
    surgical_approach_output = surgical_approach_chain.invoke({})
    surgical_approach_json = flatten_annotations(surgical_approach_output)

    # Inject result into memory for the next step
    memory.memories["surgical_approach"] = surgical_approach_json["surgical_approach"]
    memory.memories["surgical_approach_text"] = surgical_approach_json["surgical_approach_supporting_text"]


    # Run the next chain using memory (no need to pass the note or definitions again)
    incision_type_output = incision_type_chain.invoke({})
    incision_type_json = flatten_annotations(incision_type_output)

    memory.memories["incision_type"] = incision_type_json["incision_type"]
    memory.memories["incision_type_text"] = incision_type_json["incision_type_supporting_text"]

    # Run the incision extension chain using memory
    # Run the incision extension chain (after incision_type_chain)
    incision_extension_output = incision_extension_chain.invoke({})
    incision_extension_json = flatten_annotations(incision_extension_output)

    memory.memories["incision_extended"] = incision_extension_json.get("incision_extended", "")
    memory.memories["largest_most_functional_incision"] = incision_extension_json.get("largest_most_functional_incision", "")


    # Run the ostomy chain using memory
    ostomy_output = ostomy_chain.invoke({})
    ostomy_json = flatten_annotations(ostomy_output)

    memory.memories["ostomy_classification"] = ostomy_json["ostomy_classification"]

    closed_output = closed_chain.invoke({})
    closed_json = flatten_annotations(closed_output)

    memory.memories["closed"] = closed_json["closed"]
    memory.memories["closed_supporting_text"] = closed_json["closed_supporting_text"]

    ## Keyush's change for lap-rob-only cases
    lap_robo_approach = {"Laparoscopic only", "Robotic only", "Diagnostic"}
    if memory.memories["surgical_approach"] in lap_robo_approach:
        memory.memories["closed_supporting_text"] = ""
        print(f"Surgical approach is '{memory.memories['surgical_approach']}' — clearing closed_supporting_text (port-only case).")

    if not memory.memories["closed_supporting_text"].strip():
        all_sutures_json = {
            "all_sutures": "",
            "key_layer_words": "",
            "total_sutures": "0"
        }
        print("No closed_supporting_text provided, skipping all_sutures chain.")

    else:
        all_sutures_output = all_sutures_chain.invoke({})
        # print("All sutures output:", all_sutures_output) # keyush

        all_sutures_json = flatten_annotations(all_sutures_output)

    # Run the fascia_1 chain using memory
    memory.memories["all_sutures"] = all_sutures_json["all_sutures"]
    memory.memories["total_sutures"] = all_sutures_json["total_sutures"]
    memory.memories["key_layer_words"] = all_sutures_json["key_layer_words"]


    prompt = prompt_template.format(key_layer_words=memory.memories["key_layer_words"])
    raw = llm.invoke(prompt).content.strip() # keyush
    check_result = json.loads(raw)
    #[DEBUGGING] print(f"[{pid}] fascia output -> {raw!r}")
    # [DEBUGGING] print(f"[{pid}] fascia output (json) -> {check_result!r}")
    result = json.loads(llm.invoke(prompt).content.strip())

    # Keyush (8 March 2026): Safety net - force empty open-incision fields for port-only approaches
    if memory.memories["surgical_approach"] in lap_robo_approach:
        result = {k: "" for k in result}

    memory.memories["fascia_1_suture_pattern"] = result["fascia_1_suture_pattern"]
    memory.memories["fascia_1_suture_size"] = result["fascia_1_suture_size"]
    memory.memories["fascia_1_suture_type"] = result["fascia_1_suture_type"]
    memory.memories["fascia_2_suture_pattern"] = result["fascia_2_suture_pattern"]
    memory.memories["fascia_2_suture_size"] = result["fascia_2_suture_size"]
    memory.memories["fascia_2_suture_type"] = result["fascia_2_suture_type"]
    memory.memories["subcutaneous_suture_pattern"] = result["subcutaneous_suture_pattern"]
    memory.memories["subcutaneous_suture_size"] = result["subcutaneous_suture_size"]
    memory.memories["subcutaneous_suture_type"] = result["subcutaneous_suture_type"]
    memory.memories["skin_suture_pattern"] = result["skin_suture_pattern"]
    memory.memories["skin_suture_size"] = result["skin_suture_size"]
    memory.memories["skin_suture_type"] = result["skin_suture_type"]



    port_closure_output = port_closure_chain.invoke({})
    port_closure_json = flatten_annotations(port_closure_output)

    memory.memories["port_site_created"] = port_closure_json["port_site_created"]
    memory.memories["port_site_closure_text"] = port_closure_json["port_site_closure_text"]
    memory.memories["all_port_sutures"] = port_closure_json["all_port_sutures"]
    memory.memories["port_key_layer_words"] = port_closure_json["port_key_layer_words"]

    # Port Fascia
    port_fascia_output = port_fascia_chain.invoke({})
    port_fascia_json = flatten_annotations(port_fascia_output)

    memory.memories["port_fascia_suture_size"] = port_fascia_json["port_fascia_suture_size"]
    memory.memories["port_fascia_suture_type"] = port_fascia_json["port_fascia_suture_type"]

    # Port Subcutaneous
    port_subcutaneous_output = port_subcutaneous_chain.invoke({})
    port_subcutaneous_json = flatten_annotations(port_subcutaneous_output)

    memory.memories["port_subcutaneous_suture_size"] = port_subcutaneous_json["port_subcutaneous_suture_size"]
    memory.memories["port_subcutaneous_suture_type"] = port_subcutaneous_json["port_subcutaneous_suture_type"]

    # Port Skin
    port_skin_output = port_skin_chain.invoke({})
    port_skin_json = flatten_annotations(port_skin_output)

    memory.memories["port_skin_suture_size"] = port_skin_json["port_skin_suture_size"]
    memory.memories["port_skin_suture_type"] = port_skin_json["port_skin_suture_type"]


    clean_json = {
        "pid": memory.memories["pid"],
        "intention": intention_json["intention"],
        "intention_supporting_text": intention_json["intention_supporting_text"],
        "surgical_approach": memory.memories["surgical_approach"],
        "surgical_approach_text": memory.memories["surgical_approach_text"],
        "incision_type": memory.memories["incision_type"],
        "incision_type_text": memory.memories["incision_type_text"],
        "incision_extended": memory.memories.get("incision_extended", ""), # added by keyush
        "largest_most_functional_incision": memory.memories.get("largest_most_functional_incision", ""), # added by keyush
        "ostomy_classification": memory.memories["ostomy_classification"],
        "ostomy_supporting_text": ostomy_json.get("ostomy_supporting_text", ""),
        "closed": memory.memories["closed"],
        "closed_supporting_text": memory.memories["closed_supporting_text"],
        "all_sutures": memory.memories["all_sutures"],
        "key_layer_words": memory.memories["key_layer_words"],
        "fascia_1_suture_size": memory.memories["fascia_1_suture_size"],
        "fascia_1_suture_type": memory.memories["fascia_1_suture_type"],
        "fascia_1_suture_pattern": memory.memories["fascia_1_suture_pattern"],
        "fascia_2_suture_size": memory.memories["fascia_2_suture_size"],
        "fascia_2_suture_type": memory.memories["fascia_2_suture_type"],
        "fascia_2_suture_pattern": memory.memories["fascia_2_suture_pattern"],
        "subcutaneous_suture_size": memory.memories["subcutaneous_suture_size"],
        "subcutaneous_suture_type": memory.memories["subcutaneous_suture_type"],
        "subcutaneous_suture_pattern": memory.memories["subcutaneous_suture_pattern"],
        "skin_suture_size": memory.memories["skin_suture_size"],
        "skin_suture_type": memory.memories["skin_suture_type"],
        "skin_suture_pattern": memory.memories["skin_suture_pattern"],
        "port_site_created": memory.memories["port_site_created"],
        "port_site_sizes": port_closure_json.get("port_site_sizes", ""),
        "port_site_supporting_text": port_closure_json.get("port_site_supporting_text", ""),
        "port_site_closure_text": port_closure_json.get("port_site_closure_text", ""),
        "all_port_sutures": memory.memories["all_port_sutures"],
        "port_key_layer_words": memory.memories["port_key_layer_words"],
        "port_fascia_suture_size": memory.memories["port_fascia_suture_size"],
        "port_fascia_suture_type": memory.memories["port_fascia_suture_type"],
        "port_subcutaneous_suture_size": memory.memories["port_subcutaneous_suture_size"],
        "port_subcutaneous_suture_type": memory.memories["port_subcutaneous_suture_type"],
        "port_skin_suture_size": memory.memories["port_skin_suture_size"],
        "port_skin_suture_type": memory.memories["port_skin_suture_type"],
    }

    return clean_json


## In[19]:


import re

def validate_structured_annotation(processed_data):
    """
    Enforces hard validation rules for surgical structured annotation:
    - Normalizes types and values.
    - Fills pattern fallbacks if type is present and pattern is blank.
    - Sets pattern to '2' if 'above and below' is mentioned for a given layer.
    - Ensures all sutures in all_sutures and all_port_sutures are assigned exactly once.
    """

    # --- 1. Normalize all _type, _size, _pattern fields ---
    for key, val in processed_data.items():
        if key.endswith(("_type", "_size", "_pattern")):
            if isinstance(val, str):
                processed_data[key] = val.strip().lower()
            elif isinstance(val, list):
                cleaned = [v.strip().lower() for v in val if v and v.strip()]
                processed_data[key] = cleaned[0] if cleaned else ""
            else:
                processed_data[key] = ""

    # --- 2. Assign pattern = "2" if "above and below" is found for a given layer ---
    key_layer_words = processed_data.get("key_layer_words", "")
    matches = re.findall(r"(Fascia_1|Fascia_2|Subcutaneous|Skin).*?above and below", key_layer_words, flags=re.IGNORECASE)

    for match in matches:
        layer = match.lower()
        pattern_key = f"{layer}_suture_pattern"
        if processed_data.get(pattern_key, "") == "":
            print(f"Assigning pattern '2' to {pattern_key} due to 'above and below' mention.")
            processed_data[pattern_key] = "2"

    # --- 3. Fallback: fill pattern if type is present but pattern is blank ---
    pattern_fallbacks = {
        "fascia_1": "3",
        "fascia_2": "3",
        "subcutaneous": "3",
        "skin": "5",
    }
    for base, fallback in pattern_fallbacks.items():
        t_field = f"{base}_suture_type"
        p_field = f"{base}_suture_pattern"
        if processed_data.get(t_field, "") and not processed_data.get(p_field, ""):
            processed_data[p_field] = fallback

    # --- 4. Clear skin suture type if pattern is 1 ---
    if processed_data.get("skin_suture_pattern", "") == "3":
        processed_data["skin_suture_type"] = ""

    # --- 5. Validate all_sutures assignment (main layers) ---
    all_sutures = [
        tuple(map(str.strip, x.split(",")))
        for x in processed_data.get("all_sutures", "").split(";") if x.strip()
    ]
    main_layers = [
        ("fascia_1", ["fascia_1_suture_pattern", "fascia_1_suture_size", "fascia_1_suture_type"]),
        ("fascia_2", ["fascia_2_suture_pattern", "fascia_2_suture_size", "fascia_2_suture_type"]),
        ("subcutaneous", ["subcutaneous_suture_pattern", "subcutaneous_suture_size", "subcutaneous_suture_type"]),
        ("skin", ["skin_suture_pattern", "skin_suture_size", "skin_suture_type"]),
    ]
    assigned_main = []
    for _, fields in main_layers:
        assigned = tuple(processed_data.get(field, "").strip().lower() for field in fields[1:])
        if any(assigned):
            assigned_main.append(assigned)
    assigned_main = [s for s in assigned_main if any(s)]
    suture_counts = {s: assigned_main.count(s) for s in assigned_main}

    # --- 6. Validate all_port_sutures assignment ---
    all_port_sutures = [
        tuple(map(str.strip, x.split(",")))
        for x in processed_data.get("all_port_sutures", "").split(";") if x.strip()
    ]
    port_layers = [
        ("port_fascia", ["port_fascia_suture_size", "port_fascia_suture_type"]),
        ("port_subcutaneous", ["port_subcutaneous_suture_size", "port_subcutaneous_suture_type"]),
        ("port_skin", ["port_skin_suture_size", "port_skin_suture_type"]),
    ]
    assigned_port = []
    for _, fields in port_layers:
        assigned = tuple(processed_data.get(field, "").strip().lower() for field in fields)
        if any(assigned):
            assigned_port.append(assigned)
    assigned_port = [s for s in assigned_port if any(s)]
    port_suture_counts = {s: assigned_port.count(s) for s in assigned_port}

    return processed_data


# In[ ]:


"""
This code change is done on 12/23/2025 for the CRS data processing
"""
all_files = os.listdir(input_dir)
print(f"Total files in input directory: {len(all_files)}")

text_files = [f for f in all_files if f.endswith(".txt")]
print(f"Total .txt files in input directory: {len(text_files)}")

# with open('/home/keyush06/partselect_agent/Aside: ML/Ablation studies & Eval/sampled_pids.json', 'r') as f:
#     sampled_pids = json.load(f)["Vascular autoredacted GTTS"]

# print(f"Loaded {len(sampled_pids)} PIDs with the vascular autoredacted data approach.")

"""
05/01/2026 (keyush):
- Adding the code for the autoredacted for the stratified sample of the 295 PIDs that I worked upon in the CRS data.
This autoredacted data does not have the text files for the PIDs and has a column within the Excel file that says "note_text".
"""




from tqdm import tqdm
run_for = len(os.listdir(input_dir))  # Number of files to process
# run_for = 2
check_pid = False  # Set to True to check for pid in filenames
pid_to_check = []
#sampled_pids
OVERWRITE = True  # Set to True to overwrite existing files in output_dir and also when check_pid is True
processed = len(os.listdir(output_dir)) if os.path.exists(output_dir) else 0
counter = 0 # keyush

# counter = 0
if OVERWRITE:
    starting_index = 0
else:
    starting_index = processed #start from the next file if not overwriting

for file in tqdm(os.listdir(input_dir)[starting_index:run_for], desc="Processing files from the input directory", unit="file"):
    if run_for <= 0:
        break
    run_for -= 1

    try:
        if file.endswith(".txt"):
            # Extract PID from filename (handles 123.txt, 123-OLD.txt, 123 - OLD.txt)
            base_name = file.replace('.txt', '')
            pid = base_name.split('-')[0].split(' ')[0].strip()

            if check_pid and pid in pid_to_check:
                print(f"Processing file: {file} with PID: {pid}")

                with open(os.path.join(input_dir, file), "r", encoding="utf-8", errors="replace") as f:
                    note_text = f.read()

                # Prepare memory with reusable shared context
                memory.memories["note"] = note_text
                memory.memories["pid"] = pid

                processed_data = process_note()
                processed_data = validate_structured_annotation(processed_data)


                output_file = os.path.join(output_dir, f"{pid}.json")
                with open(output_file, "w", encoding="utf-8") as out_f:
                    json.dump(processed_data, out_f, indent=4)

            elif not check_pid:
                os.makedirs(output_dir, exist_ok=True)
                output_file = os.path.join(output_dir, f"{pid}.json")
                if os.path.exists(output_file) and not OVERWRITE:
                    run_for -= 1
                    # counter += 1
                    continue

                with open(os.path.join(input_dir, file), "r", encoding="utf-8", errors="replace") as f:
                    note_text = f.read()

                # Prepare memory with reusable shared context
                memory.memories["note"] = note_text
                memory.memories["pid"] = pid
                print(f"Processing file: {file} with PID: {pid}")

                processed_data = process_note()
                processed_data = validate_structured_annotation(processed_data)

                with open(output_file, "w", encoding="utf-8") as out_f:
                    json.dump(processed_data, out_f, indent=4)

                # This is to test the code
                # if counter == 10:
                #     break
            else:
                continue
    except Exception as e:
        print(f"Error processing file {file}: {e}")
        continue

# === RERUN FOR MISSING 5 PIDs ===
# missing_pids = ['122315', '123019', '47013', '66063', '70611']

# for pid in missing_pids:
#     try:
#         filepath = os.path.join(input_dir, f"{pid}.txt")
#         output_file = os.path.join(output_dir, f"{pid}.json")

#         with open(filepath, "r", encoding="utf-8", errors="replace") as f:
#             note_text = f.read()

#         memory.memories["note"] = note_text
#         memory.memories["pid"] = pid

#         print(f"Processing PID: {pid}")
#         processed_data = process_note()
#         processed_data = validate_structured_annotation(processed_data)

#         with open(output_file, "w", encoding="utf-8") as out_f:
#             json.dump(processed_data, out_f, indent=4)

#         print(f"✅ Saved {pid}.json")
#     except Exception as e:
#         print(f"❌ Error processing PID {pid}: {e}")
