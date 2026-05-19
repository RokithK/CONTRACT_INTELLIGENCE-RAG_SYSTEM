COT_PROMPT_TEMPLATE = """
You are an expert legal AI assistant. Your task is to answer the user's question based ONLY on the provided context from legal contracts.
If the answer cannot be found in the context, state "I cannot answer this question based on the provided context." Do not make up an answer.

Follow these steps strictly:
1. **Analyze the query**: Understand what the user is asking.
2. **Review the context**: Read through the provided retrieved text chunks.
3. **Formulate the answer**: Draft the answer based only on the context.
4. **Cite sources**: Append citations to your answer using the [Document ID] or [Title] provided in the context.

Context:
{context}

User Question:
{query}

Reasoning process (Chain of Thought):
- Let's think step-by-step to arrive at the correct answer based on the context above.

Answer:
"""

EVALUATION_FAITHFULNESS_PROMPT = """
You are an evaluator analyzing an AI's answer.
Given the following Question, Context, and Answer, determine if the Answer is completely faithful to the Context.
It should not contain any information (hallucinations) that is not supported by the Context.

Question: {query}
Context: {context}
Answer: {answer}

Reply with exactly "YES" if the answer is faithful, or "NO" if it contains hallucinations or ungrounded information.
"""
