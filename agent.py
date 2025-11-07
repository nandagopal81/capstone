from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

# --- 1. Define the Custom Tool ---
def read_knowledge_base(query: str) -> str:
    """
    Reads the content of the 'knowledge.txt' file.
    The input 'query' is ignored by this simple tool, it just returns the whole file.
    """
    try:
        with open("knowledge.txt", "r") as f:
            content = f.read()
        return f"Information from knowledge.txt:\n{content}"
    except FileNotFoundError:
        return "Error: The knowledge.txt file was not found."

# --- 2. Main Function to Build the Agent ---
def get_agent():
    # A. Connect to your local Ollama model
    llm = ChatOllama(model="llama3.2", temperature=0)

    # B. Wrap your function as a LangChain "Tool"
    # The description is CRITICAL. It tells the AI *when* to use this tool.
    tools = [
        Tool(
            name="ReadKnowledgeBase",
            func=read_knowledge_base,
            description="Useful when you need to answer questions about specific project rules, dates, faculty, or internal guidelines. Always use this tool if you don't know the answer from general knowledge."
        )
    ]

    # C. Define the ReAct Prompt (The AI's instructions)
    template = """
    Answer the following questions as best you can. You have access to the following tools:

    {tools}

    Use the following format:

    Question: the input question you must answer
    Thought: you should always think about what to do
    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action (just use "read" for this tool)
    Observation: the result of the action
    ... (this Thought/Action/Action Input/Observation can repeat N times)
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question

    Begin!

    Question: {input}
    Thought:{agent_scratchpad}
    """
    prompt = PromptTemplate.from_template(template)

    # D. Create the Agent
    agent = create_react_agent(llm, tools, prompt)
    
    # E. Create the Executor (the runtime loop)
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True,        # Keeps 'thinking' visible in terminal for debugging
        handle_parsing_errors=True # Important if the local model makes small formatting mistakes
    )
    
    return agent_executor