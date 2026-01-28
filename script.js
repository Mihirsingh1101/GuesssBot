document.addEventListener("DOMContentLoaded", () => {
    const chatIcon=document.getElementById("chat-icon");
    const chatWindow=document.getElementById("chat-window");
    const closeChat=document.getElementById("close-chat");
    const userInput=document.getElementById("user-input");
    const sendBtn=document.getElementById("send-btn");
    const chatBody=document.getElementById("chat-body");

    chatIcon.addEventListener("click", () => {
        chatWindow.classList.toggle("open");
    });

    closeChat.addEventListener("click", () => {
        chatWindow.classList.remove("open");
    });

    sendBtn.addEventListener("click", sendMessage);
    userInput.addEventListener("keypress", (e) => {
        if(e.key==="Enter") sendMessage();
    });

    function sendMessage(){
        const question=userInput.value.trim();
        if(question==="") return;

        addMessage(question,"user");
        userInput.value="";

        const apiUrl="http://127.0.0.1:7860/ask";

        fetch(apiUrl,{
            method:"POST",
            headers:{
                "Content-Type":"application/json"
            },
            body:JSON.stringify({question})
        })
        .then(response=>{
            if(!response.ok){
                throw new Error(`HTTP ${response.status}`);
            }
            return response.json();
        })
        .then(data=>{
            // 🔍 THIS IS THE IMPORTANT PART
            console.log("Raw backend response:", data);

            if(data.answer){
                addMessage(data.answer,"bot");
            }else{
                // show FULL response if format is unexpected
                addMessage(
                    "⚠️ Unexpected response:\n"+JSON.stringify(data,null,2),
                    "bot"
                );
            }
        })
        .catch(error=>{
            console.error("Fetch error:",error);
            addMessage("❌ Backend not reachable","bot");
        });
    }

    function addMessage(text,sender){
        const div=document.createElement("div");
        div.classList.add("message",sender);
        div.textContent=text;
        chatBody.appendChild(div);
        chatBody.scrollTop=chatBody.scrollHeight;
    }
});
