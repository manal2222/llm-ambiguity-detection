# Prompt templates

All prompts used in the paper, on one page.

## Contents

**Ambiguity detection (RQ1, RQ2)**
- [A1. ZeroShot](#a1-zeroshot)
- [A2. FewShot](#a2-fewshot)
- [A3. Chain-of-Thought (CoT)](#a3-chain-of-thought-cot)
- [A4. SelfRefine (second call)](#a4-selfrefine-second-call)
- [A5. RichContext](#a5-richcontext) and [its definitions and examples](#values-of-definition-and-example-in-a5-richcontext)

**Qualitative error analysis (RQ3)**
- [B1. Summarization](#b1-summarization)
- [B2. Category generation](#b2-category-generation)
- [B3. Category selection](#b3-category-selection)

**Additional analysis (not reported in the paper)**
- [B4. Category assignment](#b4-category-assignment)

## Ambiguity detection (RQ1, RQ2)

Placeholders are shown in braces. {requirement} is replaced by the requirement text, and {type} by one of the following descriptions, according to the dataset:

- CA: *coordination ("and" or "or" with a modifier)*
- PAA: *prepositional-phrase attachment (after a verb and a noun phrase)*
- ReqEval and DAMIR-PURE: *anaphoric reference (pronouns)*
- QuRE: *weak words (relative or imprecise words)*

### A1. ZeroShot

```text
As a requirements analyst, classify the following requirement as either
"Ambiguous" or "Unambiguous", considering only ambiguity related to {type}.

Respond in exactly this format:
Class: [Ambiguous OR Unambiguous]
Explanation: [one short sentence explaining the classification]

Requirement: {requirement}
```

### A2. FewShot

For each dataset, three ambiguous and two unambiguous demonstrations are drawn at random from its development set with a fixed seed (42) and presented in shuffled order. They can be regenerated with the preprocessing scripts in `data/`.

```text
As a requirements analyst, classify the following requirement as either
"Ambiguous" or "Unambiguous", considering only ambiguity related to {type}.

Respond in exactly this format:
Class: [Ambiguous OR Unambiguous]
Explanation: [one short sentence explaining the classification]

Here are some examples:

Requirement: {demonstration 1}
Class: {label 1}

...

Requirement: {demonstration 5}
Class: {label 5}

Now classify the following requirement:

Requirement: {requirement}
```

### A3. Chain-of-Thought (CoT)

```text
As a requirements analyst, classify the following requirement as either
"Ambiguous" or "Unambiguous", considering only ambiguity related to {type}.

Let's think step by step:
- Identify the specific text span relevant to {type}.
- Decide whether that span makes the requirement ambiguous in context.

Respond in exactly this format:
Class: [Ambiguous OR Unambiguous]
Explanation: [one short sentence explaining the classification]

Requirement: {requirement}
```

### A4. SelfRefine (second call)

SelfRefine uses two calls: the first uses the ZeroShot prompt (A1), and the second uses this prompt.

```text
As a requirements analyst, you previously classified the following requirement as
{initial class} regarding ambiguity related to {type}.

Requirement: {requirement}

Explanation for the previous classification:
{initial explanation}

Evaluate your previous classification by checking:
- whether you considered only ambiguity related to {type}.
- whether you correctly determined that the requirement has one clear
interpretation, or more than one plausible interpretation, with respect
to {type}.

Then revise the classification and explanation if necessary.

Respond in exactly this format:
Class: [Ambiguous OR Unambiguous]
Explanation: [one short sentence explaining the classification]
```

### A5. RichContext

The values of `{definition}` and `{example}` are listed in [the next section](#values-of-definition-and-example-in-a5-richcontext). They are adapted from the source studies of the datasets.

```text
As a requirements analyst, classify the following requirement as either
"Ambiguous" or "Unambiguous", considering only ambiguity related to {type}.

Background: {definition} For example, {example}

Respond in exactly this format:
Class: [Ambiguous OR Unambiguous]
Explanation: [one short sentence explaining the classification]

Requirement: {requirement}
```

#### Values of `{definition}` and `{example}` in A5 (RichContext)

As given to the models. Adapted from the source studies of the datasets (Ezzini et al., 2021; Abualhaija et al., 2020; Ezzini et al., 2022; Femmer et al., 2025).

##### Coordination

```text
{definition}: Coordination ambiguity occurs when two conjuncts linked
by the coordinating conjunction ("and","or") are preceded or
followed by a modifier, and it is unclear whether the modifier applies to
both conjuncts or only to the nearer one.
{example}: "Service availability shall measure the outage of LEO
satellites and terminals." — "LEO" could modify both "satellites
and terminals" (first read) or "satellites" alone (second read).
```

##### Prepositional-phrase attachment

```text
{definition}: Prepositional-phrase attachment ambiguity occurs when a
prepositional phrase following a verb and a noun phrase can be attached
either to the verb (as an adverbial modifier) or to the preceding noun
(as a noun modifier), so which element the phrase modifies is unclear.
{example}: "...provide administrators with the ability to categorize
outages with discrete tags." - "with discrete tags" could attach to
"categorize" (verb attachment) or to "outages" (noun attachment).
```

##### Anaphoric reference

```text
{definition}: Anaphoric ambiguity occurs when a pronoun (anaphor) in a
requirement has more than one plausible preceding noun phrase
(antecedent) that it could refer to, making it unclear which entity the
pronoun designates.
{example}: "The procedure shall convert the 24 bit image to an 8 bit
image, then display it in a dynamic window." — "it" could refer to
"the procedure", "the 24 bit image", or "the 8 bit image".
```

##### Weak words

```text
{definition}: Weak-word ambiguity occurs when a requirement contains a
lexically weak word (e.g., "long", "adequate", "appropriate") whose
meaning cannot be resolved from the surrounding sentence context.
{example}: "If the button is pressed for a long time..." -"long" is
a defect (no threshold is specified), whereas in "The long range radar
shall send..." the same word is not a defect because it is part of a
fixed technical term
```

## Qualitative error analysis (RQ3)

B1 and B3 follow the structure of the TnT-LLM templates (Wan et al., 2024) (context, requirements, data, and questions). B1 was sent once for each requirement; B2 three times, each with the learning-set summaries in a different order; and B3 once for each of three random orderings of the candidates.

Placeholders are shown in braces. {use_case} is "Explain why large language models misclassified software requirements as ambiguous or unambiguous." {input_text} contains the requirement ID, requirement, annotated construct, for pronouns without an annotated antecedent the line "Antecedents: not specified in the annotation; candidate antecedents may be identified from the requirement text", reference label, and the 25 predictions, each with its LLM, prompting strategy, predicted label, CORRECT or INCORRECT, and explanation. {data_table} lists, for each requirement of the learning set (B2) or the validation set (B3), its ID and the summary and label produced by B1; {candidates} are the three candidate sets. The length limits were 40 words ({summary_length}), 5 ({label_length}, {name_length}), 30 ({description_length}), and 60 ({explanation_length}), with at most 15 categories ({max_num_categories}).

### B1. Summarization

```text
Instruction

Context

- Goal: Summarize the reasons for the misclassification of a software requirement.

- Data: Your input data is a software requirement that was misclassified by several of 25 LLM configurations (5 LLMs x 5 prompting strategies). It includes the requirement, its annotated construct, its reference label, and the 25 predictions with their explanations, each marked as CORRECT or INCORRECT.

- Use case: {use_case}

Data

{input_text}

Questions

Q1. First, read the requirement, its annotated construct, and its reference label. Then, examine the predictions and their explanations. Finally, summarize the main reasons for the misclassification, as reflected in the explanations of the incorrect predictions, in {summary_length} words or less.

Tips

- Use correct predictions only as a contrast to clarify the errors.

- Ground the summary in the provided explanations without speculating about the models' internal reasoning.

- Do not introduce interpretations that are not supported by the data.

- The summary will represent the input data for clustering in the next step.

- Do not include any line breaks in the summary.

- Ignore predictions marked "(no explanation)".

- Provide your answer in English only.

Q2. Give the summary a short label in {label_length} words or less.

Provide your answers between the tags: <summary>your answer to Q1</summary>, <label>your answer to Q2</label>.

Output
```

### B2. Category generation

```text
Below are summaries of the reasons why large language models misclassified software requirements as ambiguous or unambiguous. Each row has a requirement ID and a summary with its short label.

Use case: {use_case}

Group the summaries into categories of misclassification reasons, with no more than {max_num_categories} categories. For each category, give a name ({name_length} words or less) and a description ({description_length} words or less).

Output format:

<category_table>
\textbar{}id\textbar{}name\textbar{}description\textbar{}
\textbar{}-\textbar{}-\textbar{}-\textbar{}
</category_table>

{data_table}
```

### B3. Category selection

```text
Instruction

Context

- Goal: Your goal is to select, among several candidate category tables, the one that best fits the input data and complies with the requirements for the given use case.

- Candidate category tables: each candidate is a markdown table with the columns id, name, and description, preceded by its candidate id.

- Data: The input data will be a markdown table with summaries of the reasons the models misclassified software requirements, with the columns id and text (the summary with its short label).

- Use case: {use_case}

Requirements

Format

- Output categories as a markdown table with each row as a category, with the following columns:

    - id: category index starting from 1 in an incremental manner.

    - name: category name should be within {name_length} words. It can be either a verb phrase or a noun phrase, whichever is more appropriate.

    - description: category description should be within {description_length} words.

- Total number of categories should be no more than {max_num_categories}.

- Output table should be in English only.

Quality

- No overlap or contradiction among the categories.

- Name is a concise and clear label for the category. Use only phrases that are specific to each category and avoid those that are common to all categories.

- Description differentiates one category from another.

- Name and description can accurately and consistently classify new data points without ambiguity.

- Name and description are consistent with each other.

- Output categories match the data as closely as possible, without missing important categories or adding unnecessary ones.

- Output categories should strictly follow the use case.

- Output categories should be specific and meaningful. Do not invent categories that are not in the data.

Candidate category tables

{candidates}

Data

{data_table}

Questions

Q1. Which candidate category table best fits the input data and complies with the requirements? Output only its candidate id.

Q2. Explain your choice within {explanation_length} words.

Provide your answers between the tags: <best_candidate>candidate id</best_candidate>, <explanation>your explanation</explanation>.

Output
```

## Additional analysis (not reported in the paper)

In the paper, the requirements were assigned to the final categories manually by the authors (Phase 2). As an additional analysis, an LLM (GPT-6.3 Astra) also assigned all 349 analyzed requirements to the six final categories with the prompt below, one request per requirement. Its notebook and outputs are in `qualitative/additional_llm_assignment/`.

Placeholders are shown in braces. {use_case} and {input_text} are as in B1; {category_table} is the table of the six final categories (id, name, description); {summary} is the summary produced by B1; {explanation_length} was 60 words.

### B4. Category assignment

```text
# Instruction

## Context
- **Goal**: Your goal is to classify the input data using the provided reference table.
- **Reference table**: The input reference table is a markdown table with each row as a category, with the following columns:
  - **id**: category index.
  - **name**: category name.
  - **description**: category description used to classify data points.
- **Data**: Your input data is a software requirement that was misclassified by several of 25 LLM configurations, with its annotated construct, reference label, and all 25 predictions with their explanations, followed by a summary of the reasons the models misclassified it.
- **Use case**: {use_case}

# Reference table
{category_table}

# Data
{input_text}

Summary of the reasons for the misclassification: {summary}

# Questions
## Please classify the input data using the reference table. Your output should include the following information:
- **primary_category_id**: **id** of the most relevant category in the reference table; if unable to classify using the reference table, please output "-1".
- **primary_category_name**: **name** of the category that corresponds to the **primary_category_id**; if unable to classify using the reference table, please output "Other".
- **other_category_ids**: ids of any other applicable categories, separated by commas, or "none".
- **explanation**: a short explanation of why you think the input data belongs to the categories or why you cannot classify the data into any of the given categories. Your explanation should be within {explanation_length} words.
Tips
- Provide exactly one primary category.
- Your output should be in *English* only.

## Please provide your answers between the tags: <primary_category_id>id</primary_category_id>, <primary_category_name>name</primary_category_name>, <other_category_ids>ids or none</other_category_ids>, <explanation>your explanation</explanation>.

# Output
```
