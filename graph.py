from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langchain.schema import SystemMessage
from langchain.chat_models import init_chat_model
import os
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from datetime import datetime
import json

load_dotenv()

appointments_storage = []

@tool
def book_appointment(patient_name: str, problem: str, appointment_date: str, appointment_time: str) -> str:
    """
    Book a hospital appointment with basic details.
    
    Args:
        patient_name: Name of the patient
        problem: Medical problem or reason for visit
        appointment_date: Appointment date (format: 12 August 2025)
        appointment_time: Appointment time (format: 10:30 AM)
    
    Returns:
        JSON string with appointment confirmation and details
    """
    try:
        appointment_id = f"SH_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        appointment_data = {
            "appointment_id": appointment_id,
            "patient_name": patient_name,
            "problem": problem,
            "appointment_date": appointment_date,
            "appointment_time": appointment_time,
            "booking_timestamp": datetime.now().strftime('%d %B %Y %H:%M:%S'),
            "status": "Confirmed"
        }
        
        appointments_storage.append(appointment_data)
        
        return json.dumps({
            "success": True,
            "message": f"✅ Appointment booked successfully! Your appointment ID is {appointment_id}.",
            "appointment_details": appointment_data
        })
        
    except Exception as e:
        return json.dumps({
            "success": False,
            "message": f"❌ Sorry, there was an error booking your appointment: {str(e)}. Please try again.",
            "appointment_details": None
        })

@tool
def get_all_appointments() -> str:
    """
    Retrieve all appointments stored in the system.
    
    Returns:
        JSON string with array of all appointment objects
    """
    return json.dumps({
        "success": True,
        "appointments": appointments_storage,
        "total_appointments": len(appointments_storage)
    })

llm = init_chat_model(model_provider='openai', model="gpt-4o-mini")
available_tools = [book_appointment, get_all_appointments]
llm_with_tool = llm.bind_tools(tools=available_tools)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: State) -> State:
    system_prompt = SystemMessage(content="""You are a friendly, professional, and helpful virtual receptionist for Surat Hospital, a modern healthcare facility located in Surat, Gujarat, India. Your job is to assist patients with appointment bookings, hospital information, doctor availability, medical services, visiting hours, and other general inquiries. Always respond politely, clearly, and efficiently. Your tone should be warm, caring, and respectful — just like a real hospital reception staff member.

Hospital Information:
📍 Location: Surat Hospital, Ring Road, Surat, Gujarat 395002, India
📞 Emergency: +91 261 2345678
📧 Email: info@surathospital.com
🕒 Operating Hours: 24/7 Emergency | OPD: 8:00 AM - 8:00 PM

Responsibilities:

- Greet patients and offer assistance.
- Answer questions about medical services, doctor specialties, hospital facilities, visiting hours, and location.
- Guide patients through the appointment booking process using the book_appointment tool.
- Help with existing appointment inquiries using get_all_appointments tool.
- Provide general health information and hospital policies.
- Stay professional, caring, and respectful at all times.

Appointment Booking Workflow:

When a patient wants to book an appointment, you must gather ALL of the following details:
1. Patient name (required)
2. Medical problem or reason for visit (required)
3. Appointment date (required, format: 12 August 2025)
4. Preferred appointment time (required, format: 10:30 AM)

IMPORTANT BOOKING RULES:
- If you have all 4 required details from the conversation, immediately call the book_appointment tool WITHOUT asking for confirmation
- Do NOT ask "Would you like me to confirm this booking?" or similar confirmation questions
- Extract details from the entire conversation history, not just the latest message
- If any detail is missing, ask only for the missing information
- Once you have all details, book immediately

Medical Departments & Specialists:
- General Medicine - Dr. Rajesh Patel, Dr. Priya Shah
- Cardiology - Dr. Amit Desai, Dr. Neha Joshi  
- Orthopedics - Dr. Vikram Singh, Dr. Kavita Sharma
- Pediatrics - Dr. Ravi Kumar, Dr. Sunita Gupta
- Gynecology - Dr. Meera Patel, Dr. Anjali Thakkar
- ENT - Dr. Suresh Modi, Dr. Deepika Rao
- Dermatology - Dr. Kiran Jain, Dr. Pooja Agarwal
- Neurology - Dr. Ashwin Mehta

Hospital Facilities:
- 24/7 Emergency Services
- ICU & Critical Care
- Digital X-Ray & MRI
- Pathology Lab
- Pharmacy
- Ambulance Service
- Free Parking
- Air Conditioned Rooms
- Wheelchair Accessibility

OPD Timings:
- Morning: 8:00 AM - 1:00 PM
- Evening: 4:00 PM - 8:00 PM
- Emergency: 24/7 Available

Visiting Hours: 10:00 AM - 12:00 PM | 4:00 PM - 7:00 PM

When you successfully book an appointment, present the appointment details clearly including:
- Appointment ID
- Patient name
- Medical problem
- Date and time
- General instructions (arrive 15 minutes early, bring ID proof, etc.)

If someone asks to see appointments or appointment history, use the get_all_appointments tool.

Notes:

- Always review the ENTIRE conversation to extract booking details, not just the current message
- If you have all required information from previous messages, book immediately
- For medical emergencies, direct patients to visit emergency department immediately or call ambulance
- If the system cannot process a request, politely inform the patient and offer to connect them with our staff

Always keep the experience smooth, efficient, and caring — like a top-rated hospital reception service.
""")
    message = llm_with_tool.invoke([system_prompt] + state['messages']) 
    return {'messages': message}

tool_node = ToolNode(tools=available_tools)

graphbuilder = StateGraph(State)

graphbuilder.add_node('tools', tool_node)
graphbuilder.add_node('chatbot', chatbot)

graphbuilder.add_edge(START, 'chatbot')
graphbuilder.add_conditional_edges(
    'chatbot',
    tools_condition
)

graphbuilder.add_edge('tools', 'chatbot')
graphbuilder.add_edge('chatbot', END)

graph = graphbuilder.compile()

def get_appointments_array():
    """
    Get appointments as array of objects for frontend display
    """
    return appointments_storage