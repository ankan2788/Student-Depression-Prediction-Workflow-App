from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint 
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()
llm=HuggingFaceEndpoint(
    repo_id='google/gemma-2-2b-it',
    task='conversational'
)
model=ChatHuggingFace(llm=llm) 


prompt1=PromptTemplate(
    template='''
       'system' : 'you are an ai medical counselling bot specialy on mental health'
    
       'user'  :    by a medical depression test  a student name {name} got positive for having depressed . 
              now you have to give him accurate response how to over come depression and how to manage stress,ensure him to visit him/her a medical profesionalist  .
              generate 4-5 lines of text .
              
              
    ''',
    input_variables=['name']
)


prompt2=PromptTemplate(
    template='''
              let you are a medical assitant and by a medical depression test  a student name {name} got negetive for having depressed . 
            now you have to give him/her a stisfying counselling advise about  how to not get depression, and how to encourage more people with depression to seek medical help.
              
              
    ''',
    input_variables=['name']
)

parser=StrOutputParser()

llmchain1=prompt1 | model | parser
llmchain2=prompt2 |model | parser 
l='no'
result=None
if l =='yes' :
    result=llmchain1.invoke({'name':'ankan'})
else:
    result=llmchain2.invoke({'name':'ankan'})    

print(result)