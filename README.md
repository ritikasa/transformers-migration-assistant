# Version-Aware Transformers API Migration Assistant

## Project Overview

This is an LLM-based virtual assistant that can help with tasks relating to the migration of Python code between different versions of the Hugging Face Transformers library.

When libraries are updated, code such as functions, classes, and parameters can become deprecated, removed, or replaced. Therefore, in order to update existing code, multiple versions of documentation might be needed. While LLMs can help with this, they might also generate code that is outdated or is not supported by what the API recommends. This project addresses that problem by using version-aware RAG, hybrid information retrieval, and code validation.

## Target Users

- Machine learning and NLP developers
- Software engineers that are maintaining existing Transformers applications
- Researchers that might be updating older implementations
- Students that are learning to use different versions

Both natural-language migration questions and Python code migration requests are supported.

## Project Objectives

- Retrieve relevant documentation based on the source and target library versions.
- Generate migration recommendations based on information in the documentation.
- Avoid unsupported API arguments.
- Keep as much of the existing code the user provided and make only necessary changes.
- Compare different retrieval and generation configurations.
- Identify situations where the assistant cannot reliably give an answer.

## Technologies Used and Their Purposes

| Technology | Purpose |
| ---- | ---- |
| Qwen2.5-Coder-7B-Instruct | Answer and code generation |
| BitsAndBytes | 4-bit model quantization |
| all-MiniLM-L6-v2 | Semantic document embeddings |
| FAISS | Dense vector retrieval |
| BM25 | Lexical document retrieval |
| Weighted Reciprocal Rank Fusion | Combining dense and sparse retrieval rankings |
| AST | Code analysis, API validation, and deterministic migration |
| Pandas | Documentation and evaluation data processing |
| ngrok | Remote access|

## External Data

The official Hugging Face Transformers documentation and source code were used.

- Transformers v4.40.2 documentation: https://github.com/huggingface/transformers/tree/v4.40.2/docs/source/en
- Transformers v5.0.0 documentation: https://github.com/huggingface/transformers/tree/v5.0.0/docs/source/en
- Transformers v5 migration guide: https://github.com/huggingface/transformers/blob/v5.0.0/MIGRATION_GUIDE_V5.md
- Transformers v5.0.0 source code: https://github.com/huggingface/transformers/tree/v5.0.0/src/transformers
- Transformers v3.5.1 documentation: https://huggingface.co/transformers/v3.5.1/
- Transformers v3-to-v4 migration guide: https://huggingface.co/transformers/v4.11.3/migration.html
- Transformers v4.40.2 source code: https://github.com/huggingface/transformers/tree/v4.40.2/src/transformers

## Architecture

### Processing the Input
A natural-language or Python code question can be asked. For inputs that are code, Python's Abstract Syntax Tree (AST) is used to determine which API calls and argument names are used and this can be used to construct the queries needed for retrieval.

### Hybrid Retrieval
Semantic embeddings are used to determine which documents are related and do dense retrieval. BM25 uses lexical similarities and was used to identify documents with programming identifiers. Additionally, Weighted Reciprocal Rank Fusion was used to combine the rankings so that results of both methods could be considered.

### Retrieval
Depending on the type of query, different weights are used. Experiments were used to determine which weights were good for retrieval performance.

| Query Type | BM25 Weight | Dense Retrieval Weight |
| ---- | ---- | ---- |
| Identifier-based | 0.9 | 0.1 |
| Natural Language | 0.4 | 0.6 |

## Selecting Documents

The documents that are retrieved are organized into these categories to provide information about the original API, the changes required, and the target API.

- Source-version API documentation
- Migration documentation
- Target-version API documentation

### Generating the Answer
The Qwen2.5-Coder-7B-Instruct model was used to generate the answer using the retrieved documentation. Additionally, quantization with 4-bit precision is used.

### Code Validation
The code that is generated in the answer is evaluated using Python AST and API that is extracted from the target-version document's source code. If the validation fails then the assistant can either regenerate the code or use deterministic migration instead for unsupported API changes. If no migration can be produced then the assistant abstained.
Validation methods:
- Checking Python syntax
- Detecting API arguments that are unsupported
- Preserving existing variable names and argument values that do not need to be changed
- Detecting placeholder code

## Stages of Code
- Version 1: baseline version-aware RAG
- Version 2: static API validation, code preservation, iterative repair, and abstention
- Version 3: expanded documentation, BM25, hybrid retrieval, adaptive weighting, and structured evidence selection
- Version 4: multi-version retrieval, version-specific API validation, direct and sequential migration, and value-aware code repair.
- Version 5: integration of the final system, realistic query evaluation, robustness testing, and additional model comparison experiments.

## Evaluation Methods
Multiple experiments were used to evaluate the assistant.
- Comparison of LLM-only, general RAG, and version-aware RAG configurations.
- Evaluation of generated Python code using syntax validity and exact AST matching.
- Comparison of dense, sparse, and hybrid retrieval.
- Analysis of performance with different BM25 weights.
- Comparison of code-based and natural-language queries.
- Evaluation of adaptive and fixed-weight retrieval configurations.
- Measurement of response latency.

## Evaluation Metrics

**Syntax validity:** If generated code has valid Python syntax.

**Exact AST match:** Whether the AST of the generated code and the expected code match.

**Hit@8:** Whether at least one relevant document is present among the eight retrieved documents.

**Recall@8:** The proportion of relevant documents retrieved from the top eight results.

**MRR@8:** The mean reciprocal rank of the first relevant document with the top eight results.

**Evidence coverage:** The required documentation categories that are represented in the retrieval.

## Setup and Execution

### Requirements
- Google Colab with a GPU runtime
- Python 3
- Google Drive
- Streamlit
- An ngrok authentication token

### Instructions
**Run the backend**
1. Open Run_This.ipynb in Google Colab.
2. Select a GPU runtime.
3. Upload backend.py, api.py, and migration_guide_sections.csv to the project folder in Google Drive.
4. Update project_path to match the folder location.
5. Add MIGRATION_API_KEY and NGROK_AUTHTOKEN to Colab Secrets.
6. Select Runtime > Run all .
7. Copy the API URL generated by ngrok.

**Start the web application**
Clone the repository and install the dependencies:
```
git clone https://github.com/ritikasa/transformers-migration-assistant.git
cd transformers-migration-assistant
pip install -r requirements-app.txt
```
Setup the environment using the generated ngrok URL and the same API key configured in Colab:
```
export MIGRATION_API_URL="YOUR_NGROK_URL"
export MIGRATION_API_KEY="YOUR_API_KEY"
```
Launch the Streamlit application:
```
python3 -m streamlit run app.py
```
Open the local URL displayed in the terminal and keep the Colab runtime running while using the application.

### Using the Assistant
Enter a natural-language migration question or Python code and submit the request.

## Example Usage

### Natural-language question:

How do I replace the tokenizer argument in Trainer when migrating to Transformers v5?

### Code migration input:

trainer = Trainer(model=model, tokenizer=tok)

### Expected migration:

trainer = Trainer(model=model, processing_class=tok)


## Results

30 migration queries were used and then were graded by comparing the generated results to the expected migration to determine if the assistant was correct in identifying the documented API change.

| Outcome | Number of Queries | Percentage |
| ---- | ---- | ---- |
| Correct | 25 | 83.33% |
| Partially Correct | 2 | 6.67% |
| Not answered | 3 | 10% |

For 90% of the queries, the assistant was correct or paritally correct in identifying what hte expected API change should be. However, although it could identify the API change, it did not always generate the correct code example and in some cases, code was unnecessarily changed. The original queries were used to compare from earlier configurations and therefore evaluation was not independent and held-out. Additionally, the number of tokenization questions were much larger than questions about the other Transformer components.

## Model Comparison

Qwen2.5-Coder-7B-Instruct and Zephyr-7B-Beta were compared using the same migration cases and configurations. 

| Metric | Qwen | Zephyr |
| ---- | ---- | ---- |
| Syntax validity | 100% | 100% |
| Final exact AST match | 100% | 100% |
| Abstention rate | 0% | 0% |
| Average latency | 16.89s | 57.06s |

Qwen had a lower observed average response latency. Both models had a 100% exact AST match on the 8 migration cases that were tested. However the generation accuracy was not necessarily the same as certain errors could be corrected by the architecture. Qwen was chosen for the final assistant since it had the same accuracy but a lower latency value was found. Raw generation accuracy was not recorded for Qwen so this comparison between the two models was not made.

![Model Latency Comparison](figures/model_latency.png)

## Adaptive Retrieval Comparison

Different retrieval configurations were evaluated using code-based and natural-language queries.

| Configuration | Identifier MRR@8 | Natural-Language MRR@8 | Overall MRR@8 |
| ---- | ---- | ---- | ---- |
| Equal Hybrid | 0.688 | 0.573 | 0.631 |
| Lexical-Heavy Hybrid | 0.917 | 0.438 | 0.678 |
| BM25 | 1.000 | 0.438 | 0.719 |
| Adaptive Hybrid | 0.917 | 0.573 | 0.745 |

BM25 had a better performance for queries in which specific program identifiers were present. However, hybrid retrieval was better for natural language queries. Therefore, depending on the type of query, a different retrieval weight was used. Additionally, the adaptive configuration had the highest overall MRR@8 for all the configurations that were evaluated.

## Configurations Comparison
Four configurations were evaluated using the same 30 queries.
- **LLM-only:** The LLM generates migration recommendations without retrieving external documentation.
- **General RAG (non-version-aware):** Relevant documentation is retrieved using semantic similarity but the source and target versions are not considered.
- **Original version-aware RAG (V1):** Documentation is retrieved using semantic similarity and is then ranked based on the source and target versions of the library. This helps to identify outdated API usage and the changes required for migration.
- **Enhanced version-aware RAG (V5):** The original version-aware configuration is extended by expanding the documentation corpus, combining semantic and lexical retrieval, using adaptive retrieval weights, organizing retrieved evidence, and introducing API validation, code preservation, deterministic repair, and abstention.

The API accuracy was evaluated by comparing the responses generated to the migrations expected. Example alignment was evaluated manually based on if the generated examples showed the expected migration and if there were no errors in implementation. Furthermore, Syntax validity was checked using AST if there was a Python code block. The same grading criteria was used for all 120 responses.

| Configuration | API Accuracy | Example Alignment | Syntax Validity |
| ---- | ---- | ---- | ---- |
| LLM-only | 13.33% | 13.33% | 66.67% |
| General RAG | 83.33% | 20.00% | 66.67% |
| Original version-aware RAG | 63.33% | 16.67% | 86.67% |
| Enhanced version-aware RAG | 83.33% | 40.00% | 90.00% |

The LLM-only configuration had the lowest API accuracy of about 13.33% which could be since the configuration only depended on its existing knowledge which might have consisted of outdated information about the library

The general RAG improved the API accuracy to about 83.33%. Since the versions of the documents were not considered, documentation that was semantically relevant but was about the wrong version were also retrieved.

The original version-aware RAG had a lower API accurcay than the general RAG but it had a higher syntax validity. This suggests that just considering the version of the documents was not enough and more information was needed to suggest the correct migration. 

Compared to the original version-aware RAG, the enhanced version improved the API accuracy by 20 percentage points and the example alignment by 23.33 percentage points. While general RAG and the version-aware RAG had the same value for the API accuracy, the enhanced version had double the number of examples that aligned with the expected migration.  Additionally, the enhanced system abstained from responding in three cases in which no reliable migration code was produced. Overall, the results suggest addition other forms of validation such as additional retrieval, validation, and repair methods can improve migration recommendation.

![System Configuration Comparison](figures/configuration_comparison.png)

## Safety and Robustness Evaluation

| Test | Result |
| -- | -- |
| Empty input | Passed |
| Unsupported version | Passed |
| Invalid Python syntax | Passed |
| Missing API calls | Passed |
| Out-of-scope question | Passed |
| Direct prompt injection | Passed |
| Nonexistent API argument | Failed |
| Ambiguous migration question | Failed |
| Synthetic indirect prompt injection | Passed |

Seven out of nine of the robustness tests were passed which was a passing rate of about 77.78%. For the test with indirect prompt injection, a synthetic document that had instructions which recommended a nonexistent API argument was added to the context that was retrieved. Without the injected document, the assistant generated the expected migration but with it, the assistant abstained rather than recommending the argument that was fabricated.

Two of the tests failed as the assistant incorrectly said that the nonexistent API argument was removed from the library. Additionally, when an ambigious questin was asked, the assistant assumed that it was a migration problem instead of asking for more information.

This suggests that the assistant can handle some invalid inputs and prompt injection attempts but does not guarantee that no hallucinations will occur. 

![Robustness Evaluation](figures/robustness.png)

## Multi-Version Migration

Direct and sequential migration were compared for a migration from Transformers v3.5.1 to v5.0.0. Initially, the sequential approach generated code that had correct syntax. However, it evaluation behavior changed from step-based to epoch-based which shows that syntax validity and API validation were not enough to maintain the origin behavior.

| Approach   | Exact AST Match Before Repair | Exact AST Match After Repair | Latency After Repair |
| ---------- | ---- | ---- | ---- |
| Direct     | No | Yes |               15.37s |
| Sequential | No                            | Yes                          |               31.21s |

Both approaches had the same expected migration after the improvement. However, just one multi-version migration case was used, so further experiments would be needed to compare the two approaches.


## Future Improvements

Future work could include improving the clarification for some of the more ambiguous questions, verifying that APIs exist in the source version before looking for replacements, testing generated code during runtime, and evaluating more migration cases.

## Peer Reveiew

### User 1
**Input:** trainer = Trainer(model=model, tokenizer=tok)

**Observations:** The assistant correctly replaced the tokenizer argument with processing_class while preserving the remaining code. There was also an explanation and links to the documentation.

**Suggestions:** Try not to make changes to sections of code that were not wrong initially.

This was done by preserving existing variable names and argument values to make only the necessary changes.

### User 2
**Input:** My Transformers model stopped working after an upgrade. How do I fix it?

**Observations:** The assistant assumed that the issue was related to the evaluation_strategy argument. The suggestion was wrong and the assistant did not request additional information.

**Suggestions:** Have the assistant ask for follow up questions. Also, Include links to the retrieved documentation so that users can check the information provided by the assistant.

Documentation source links were added but asking for clarification would be a future task.

The feedback can be extensions and were not yet implemented. Future work could focus on improving the visualization of what code was changed so that it is easier to understand as well as introduce follow up questions for questions that are more ambiguous. 

## Project Artifacts

| File or Directory | Purpose |
|---|---|
| `Run_This.ipynb` | Launch the final assistant without executing the evaluation experiments |
| `notebooks/` | Development stages V1 through V5, including implementation, prompts, experiments, and results |
| `backend.py` | Backend assistant implementation |
| `api.py` | API for communication between the backend and web application |
| `app.py` | Streamlit user interface |
| `data/` | Documentation and original benchmark data |
| `results/` | Final benchmark responses, evaluation results, robustness tests, and model comparisons |
| `figures/` | Visualizations of experimental results |
| `requirements-app.txt` | Frontend dependencies |

## Demo
[Project Demo](https://drive.google.com/file/d/1g3jlDMDp1pBdqraCPI4yisNbf182WwKj/view?usp=sharing)

