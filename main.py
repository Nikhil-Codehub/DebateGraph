import os
import json
import time
from datetime import datetime
from typing import TypedDict, List
from dotenv import load_dotenv

# --- IMPORTS FOR GROQ ---
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from termcolor import colored

# Load Environment Variables
load_dotenv()

# --- CONFIGURATION ---
LOG_FILE = f"debate_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
MAX_ROUNDS = 8 

# --- INITIALIZE GROQ ---
if not os.getenv("GROQ_API_KEY"):
    print(colored("Error: GROQ_API_KEY not found in .env file.", "red"))
    exit(1)

# Using Llama 3 on Groq (Fast & Smart)
llm = ChatGroq(
    model="llama-3.3-70b-versatile", 
    temperature=0.7
)

# --- STATE DEFINITION ---
class DebateState(TypedDict):
    topic: str
    messages: List[dict]
    current_round: int
    next_speaker: str
    summary: str
    winner: str

# --- LOGGING UTILITY ---
def log_event(event_type: str, details: dict):
    entry = {
        "timestamp": datetime.now().isoformat(),
        "type": event_type,
        "details": details
    }
    try:
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        print(f"Logging error: {e}")

# --- NODES ---

def user_input_node(state: DebateState):
    print(colored(f"\n🎤 Debate Topic: {state['topic']}", "cyan", attrs=["bold"]))
    log_event("NODE_START", {"node": "UserInputNode", "topic": state['topic']})
    return {
        "current_round": 1,
        "next_speaker": "AgentA",
        "messages": [],
        "summary": "Debate started."
    }

def agent_node(state: DebateState, agent_name: str, persona: str):
    log_event("NODE_START", {"node": agent_name, "round": state['current_round']})

    # Context Slicing: Only see the last argument
    previous_arg = state['messages'][-1]['content'] if state['messages'] else "No previous argument."
    
    prompt = (
        f"You are a {persona} debating '{state['topic']}'.\n"
        f"Round {state['current_round']}/{MAX_ROUNDS}.\n"
        f"Opponent's Argument: {previous_arg}\n"
        "Your task: Provide a concise rebuttal (max 2 sentences). Do not repeat yourself."
    )
    
    try:
        # Groq is fast, direct invoke is fine
        response = llm.invoke([HumanMessage(content=prompt)])
        content = response.content.strip()
    except Exception as e:
        content = f"(API Error: {str(e)})"
        print(colored(f"Error: {e}", "red"))

    # CLI Output
    color = "green" if agent_name == "AgentA" else "yellow"
    print(colored(f"[{state['current_round']}] {agent_name} ({persona}):", color), content)

    # Tiny pause just for visual effect (Groq doesn't need long waits)
    time.sleep(1) 

    new_message = {"round": state['current_round'], "agent": agent_name, "content": content}
    return {"messages": state['messages'] + [new_message]}

def node_agent_a(state: DebateState):
    return agent_node(state, "AgentA", "Scientist")

def node_agent_b(state: DebateState):
    return agent_node(state, "AgentB", "Philosopher")

def memory_node(state: DebateState):
    current = state['current_round']
    next_round = current + 1
    
    # Toggle Speaker
    next_speaker = "AgentB" if state['next_speaker'] == "AgentA" else "AgentA"
    
    return {"current_round": next_round, "next_speaker": next_speaker}

def judge_node(state: DebateState):
    print(colored("\n⚖️  Judge is deliberating...", "magenta"))
    
    transcript = "\n".join([f"{m['agent']}: {m['content']}" for m in state['messages']])
    
    prompt = (
        f"Topic: {state['topic']}\n"
        f"Transcript:\n{transcript}\n\n"
        "Who won? Why? Return ONLY valid JSON format: "
        "{'winner': 'AgentA or AgentB', 'reason': '...'}"
    )
    
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        # Clean up JSON if LLM adds markdown markers
        clean_json = response.content.replace("```json", "").replace("```", "").strip()
        verdict = json.loads(clean_json)
    except:
        verdict = {"winner": "Undecided", "reason": "Judge failed to parse JSON or API error."}

    print(colored(f"\n🏆 Winner: {verdict.get('winner')}", "magenta", attrs=["bold"]))
    print(colored(f"Reason: {verdict.get('reason')}", "white"))
    
    log_event("JUDGMENT", verdict)
    return {"winner": verdict.get('winner')}

def logger_node(state: DebateState):
    print(colored(f"\n💾 Log saved to {LOG_FILE}", "blue"))
    return {}

# --- EDGES ---
def round_controller(state: DebateState):
    if state['current_round'] > MAX_ROUNDS:
        return "judge"
    return "agent_a" if state['next_speaker'] == "AgentA" else "agent_b"

# --- GRAPH BUILD ---
workflow = StateGraph(DebateState)
workflow.add_node("UserInput", user_input_node)
workflow.add_node("AgentA", node_agent_a)
workflow.add_node("AgentB", node_agent_b)
workflow.add_node("Memory", memory_node)
workflow.add_node("Judge", judge_node)
workflow.add_node("Logger", logger_node)

workflow.set_entry_point("UserInput")

workflow.add_conditional_edges("UserInput", round_controller, {"agent_a": "AgentA", "agent_b": "AgentB", "judge": "Judge"})
workflow.add_edge("AgentA", "Memory")
workflow.add_edge("AgentB", "Memory")
workflow.add_conditional_edges("Memory", round_controller, {"agent_a": "AgentA", "agent_b": "AgentB", "judge": "Judge"})
workflow.add_edge("Judge", "Logger")
workflow.add_edge("Logger", END)

app = workflow.compile()

# --- RUN ---
def main():
    try:
        # Generate DAG Image if user has graphviz installed
        graph_png = app.get_graph().draw_mermaid_png()
        with open("debate_dag.png", "wb") as f:
            f.write(graph_png)
        print("Diagram saved to debate_dag.png")
    except:
        pass

    topic = input("Enter debate topic: ") or "AI Safety"
    initial_state = {
        "topic": topic,
        "messages": [],
        "current_round": 1,
        "next_speaker": "AgentA",
        "summary": "",
        "winner": ""
    }
    for event in app.stream(initial_state):
        pass

if __name__ == "__main__":
    main()