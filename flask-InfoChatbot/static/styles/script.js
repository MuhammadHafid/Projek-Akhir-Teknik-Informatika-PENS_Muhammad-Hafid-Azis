document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("chat-form");
    const input = document.getElementById("user-input");
    const chatBox = document.getElementById("chat-box");

    function appendMessage(sender, message, isRelated = false) {
        const msgDiv = document.createElement("div");
        msgDiv.classList.add("chat-message", sender);
        msgDiv.innerHTML = isRelated ?
            `<div class="related-title">${message}</div>` :
            `<div class="message">${message}</div>`;
        chatBox.appendChild(msgDiv);
        chatBox.scrollTop = chatBox.scrollHeight;
    }

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const userInput = input.value.trim();
        if (!userInput) return;

        appendMessage("user", userInput);
        input.value = "";

        try {
            const response = await fetch(`/chatbot?msg=${encodeURIComponent(userInput)}`);
            const data = await response.json();

            appendMessage("bot", data.message);

            if (data.related && data.related.length > 0) {
                appendMessage("bot", "Pertanyaan terkait:", true);
                data.related.forEach(item => {
                    appendMessage("bot", `• ${item.pertanyaan} (skor: ${item.skor})`);
                });
            }
        } catch (error) {
            appendMessage("bot", "Terjadi kesalahan saat menghubungi server.");
        }
    });
});