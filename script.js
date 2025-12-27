document.addEventListener("DOMContentLoaded", () => {
    const chatIcon = document.getElementById('chat-icon');
    const chatWindow = document.getElementById('chat-window');
    const closeChat = document.getElementById('close-chat');
    const userInput = document.getElementById('user-input');
    const sendBtn = document.getElementById('send-btn');
    const chatBody = document.getElementById('chat-body');

    // Toggle chat window
    chatIcon.addEventListener('click', () => {
        chatWindow.classList.toggle('open');
    });

    closeChat.addEventListener('click', () => {
        chatWindow.classList.remove('open');
    });

    sendBtn.addEventListener('click', sendMessage);
    userInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            sendMessage();
        }
    });

    function sendMessage() {
        const question = userInput.value.trim();
        if (question === "") return;

        addMessage(question, 'user');
        userInput.value = '';

        // This URL must match the port in your app.py file (default is 8080)
        const apiUrl = 'http://127.0.0.1:8080/ask';

        // Display a "thinking" message to the user
        addMessage("Thinking...", 'bot', true);

        fetch(apiUrl, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ question: question }),
        })
            .then(response => {
                if (!response.ok) {
                    throw new Error(`HTTP error! status: ${response.status}`);
                }
                return response.json();
            })
            .then(data => {
                removeThinkingMessage();
                if (data.answer) {
                    addMessage(data.answer, 'bot');
                    if (data.sources && data.sources.length > 0) {
                        const sourcesText = "Sources: " + data.sources.join(', ');
                        addMessage(sourcesText, 'sources');
                    }
                } else if (data.error) {
                    addMessage(`Server Error: ${data.error}`, 'bot');
                } else {
                    addMessage('Sorry, I received an unexpected response.', 'bot');
                }
            })
            .catch(error => {
                removeThinkingMessage();
                console.error('Fetch Error:', error);
                addMessage(`Error: Could not connect to the chatbot. Is the Python server running? Details: ${error.message}`, 'bot');
            });
    }

    function addMessage(text, sender, isThinking = false) {
        const messageDiv = document.createElement('div');
        messageDiv.classList.add('message', sender);
        messageDiv.textContent = text;
        if (isThinking) {
            messageDiv.id = 'thinking-message';
        }
        chatBody.appendChild(messageDiv);
        chatBody.scrollTop = chatBody.scrollHeight;
    }

    function removeThinkingMessage() {
        const thinkingMsg = document.getElementById('thinking-message');
        if (thinkingMsg) {
            thinkingMsg.remove();
        }
    }
});