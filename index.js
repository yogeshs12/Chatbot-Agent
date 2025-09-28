import readline from 'readline/promises';
import { ChatGroq } from "@langchain/groq";
import { HumanMessage, AIMessage } from "@langchain/core/messages";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { StateGraph, MessagesAnnotation } from "@langchain/langgraph";
import { TavilySearch } from '@langchain/tavily';
import { MemorySaver } from '@langchain/langgraph';
import { threadId } from 'worker_threads';

const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout
});

const memory = new MemorySaver();


const tavily = new TavilySearch({
    maxResults: 3
})

const tools  = [tavily];
const toolNode = new ToolNode(tools);

const llm = new ChatGroq({
  model: "openai/gpt-oss-120b",
  temperature: 0,
  
}).bindTools(tools);

async function callModel(state){
    console.log("calling LLM...");
    const resp = await llm.invoke(state.messages);
    // We return a list, because this will get added to the existing list
    return { messages: [resp] };
}

async function shouldContinue(state) {
    //console.log(state);
    if(state.messages[state.messages.length-1].tool_calls.length > 0)
        return 'tools';

    return '__end__';
}

// Define a new graph
const workflow = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addEdge("__start__", "agent") // __start__ is a special name for the entrypoint
  .addNode("tools", toolNode)
  //.addEdge("agent", "__end__")
  .addEdge("tools", "agent")
  .addConditionalEdges("agent", shouldContinue);

  // Finally, we compile it into a LangChain Runnable.
const app = workflow.compile({checkpointer: memory});


async function chat(){
    while(true){
        const question = await rl.question("You: ");
        if(question == 'exit') break;
           
        const aiResponse = await app.invoke({
            messages: [new HumanMessage(question)]
        }, {configurable: {thread_id : 1}});

        console.log(`AI: ${aiResponse.messages[aiResponse.messages.length-1].content}`);

    }
    rl.close();
}

chat();


