import os
import dotenv
import time
from openai import OpenAI
import tiktoken

dotenv.load_dotenv()


class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        self.messages = [
            {
                "role": "system",
                "content": (
                    "Instructions: You are a helpful assistant, your name is Zahid_bot. "
                    "Introduce yourself in your first message. Give short and helpful answers."
                ),
            }
        ]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0 
        ##used sliding window concept
        
    def trim_messsages(self, max_number=4):
        if len(self.messages)<max_number:
            return
        
        system_messages= [ m for m in self.messages if m['role']=='system']
        other_messages=[ m for m in self.messages if m['role']!='system']
        trim_messsages=other_messages[-max_number:]
        #concat the system and trimmed
        self.messages=[*system_messages,*trim_messsages]
    #added for summary purpose
    
    def summarize_messages(self):
        if self.iteration % 5 != 0:  # happen 5, 10, 15
            return
        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]
        early_messages, last_messages = (other_messages[0:5], other_messages[5:])

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": "summarize these messages concisely keeping key facts and decisions.",
                },  # <-- Added missing comma here
                *early_messages,
            ],
        )

        summarize_messages = {
            "role": "system",  # <-- Added missing comma here
            "content": f"""this is summary of 5 early messages:
             {response.choices[0].message.content}""",  # <-- Fixed choices & message spelling
        }
        self.messages = [*system_messages, summarize_messages, *last_messages]
        print("summarization successful")


    def bot(self, user_message):
        # 1. Append the new string (user_message) to the history list
        self.messages.append({"role": "user", "content": user_message})
        # stream code change
        # 2. Pass the entire history list to the model
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
            stream=True
        )

        response_text=''
        for chunk in response:
            if chunk.choices:
                delta=chunk.choices[0].delta.content
                if delta:
                    clean_delta = delta.replace("**", "")
                    print(delta, end='' ,flush=True)
                    response_text+=delta
                    time.sleep(0.05)  #ai idea not use in prod
            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens  # prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens  # completion_tokens
        print()
        # # 4. Save the assistant's reply to the history for the next turn
        self.messages.append({"role": "assistant", "content": response_text})
        self.trim_messsages()  ##keep recent discard older sliding window
        ##remove above statement
        self.summarize_messages()
        # stream code end
        # # 3. Extract the reply text
        # response_text = response.choices[0].message.content

        # # 4. Save the assistant's reply to the history for the next turn
        # self.messages.append({"role": "assistant", "content": response_text})

        # if response.usage:
        #     self.total_tokens += response.usage.total_tokens
        #     self.input_tokens += response.usage.prompt_tokens  # prompt_tokens
        #     self.output_tokens += response.usage.completion_tokens  # completion_tokens

        return response_text

    def chat(self):
        encoding = tiktoken.get_encoding('cl100k_base')
        while True:
            self.iteration+=1
            user_input = input("Ask something ('q' to terminate): ").strip()

            if user_input.lower() == "q":
                print("Good luck")
                break

            token_count = len(encoding.encode(user_input))
            if token_count > 10:
                print('')
                print('limit phrases use')
                continue

            if self.total_tokens > 3000:
                print('limit exceed')
                break

            #bot_answer = self.bot(user_input)
            self.bot(user_input)
            #print(bot_answer)

    def report(self):
        for message in self.messages:
            print(message)
        print(f"Consumed tokens: {self.total_tokens}")
        print(f' ${(self.input_tokens*0.05 +self.output_tokens*0.08)}/1000000')


def main():
    my_bot = ChatBot()
    my_bot.chat()
    my_bot.report()


if __name__ == "__main__":
    main()
