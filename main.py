from smolagents import CodeAgent, OpenAIModel, ToolCallingAgent, DuckDuckGoSearchTool, GoogleSearchTool, VisitWebpageTool, FinalAnswerTool, Tool, tool

from langchain_community.docstore.document import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever


import datetime, dotenv, os
try:  # optional local module, not part of this repo
    from address_engine.address_splitter import split_address
except ImportError:
    split_address = None

from rich.console import Console
from rich.markdown import Markdown
console = Console()
dotenv.load_dotenv()

# Tools
@tool
def get_current_time():
    """
    Get the current time.
    """
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def estimate_budget(destination: str, days: int) -> str:
    """
    Estimate the budget of the trip based on the destination and number of days.
    
    Args:
        destination: The destination of the trip
        days: The number of days of the trip
    
    Returns:
        The estimated budget
    """
    destinations = {
        "town": 65,
        "countryside": 40,
        "beach": 20,
        "city": 80
    }
    total = destinations.get(destination.lower(), 75) * days
    return f"Estimated budget: ${total} for {days} days in {destination}."

@tool
def generate_packing_list(climate: str, duration: int) -> str:
    """
    Generates a packing list based on climate and trip duration.
    
    Args:
        climate: The climate type ('tropical', 'cold', 'temperate', 'desert')
        duration: Trip duration in days
    """
    base_items = ["passport", "phone charger", "medications", "toiletries"]
    
    climate_items = {
        "tropical": ["sunscreen", "light clothes", "swimwear", "insect repellent", "hat"],
        "cold": ["warm jacket", "thermal wear", "gloves", "scarf", "boots"],
        "temperate": ["light jacket", "comfortable shoes", "umbrella", "layers"],
        "desert": ["sunscreen", "light breathable clothes", "hat", "sunglasses", "water bottle"]
    }
    
    items = base_items + climate_items.get(climate.lower(), ["comfortable clothes"])
    
    # Add extra underwear/socks based on duration
    if duration > 3:
        items.append(f"{duration} pairs of underwear and socks")
    
    return f"Packing list for {duration}-day {climate} trip: {', '.join(items)}"

class ActivityRecommenderTool(Tool):
    name="activity_recommender"
    description="""
    Recommends activities based on the traveler type and destination.
    Returns personalized activity suggestions
    """

    inputs = {
        "traveler_type": {
            "type": "string",
            "description": "Type of traveler: 'adventure', 'relaxation', 'culture', or 'family'",
        },
        "destination_type": {
            "type": "string",
            "description": "Type of destination: 'beach', 'city', 'mountain', or 'countryside'",
        }
    }

    output_type = "string"

    def forward(self, traveler_type: str, destination_type: str):
        activities = {
            ("adventure", "beach"): "Try surfing, jet skiing, parasailing, and snorkeling at sunrise!",
            ("adventure", "city"): "Go for bike tours, street art walks, rooftop climbing, and food challenges!",
            ("adventure", "mountain"): "Plan hiking, rock climbing, zip-lining, and camping under the stars!",
            ("relaxation", "beach"): "Enjoy spa sessions, sunset watching, beach yoga, and leisurely swims.",
            ("relaxation", "city"): "Visit cozy cafes, enjoy spa treatments, stroll through parks, and go to museums.",
            ("relaxation", "mountain"): "Try meditation retreats, scenic cable car rides, hot springs, and nature walks.",
            ("culture", "city"): "Explore museums, attend theater shows, take cooking classes, and visit historical sites.",
            ("culture", "countryside"): "Visit local farms, attend traditional festivals, learn local crafts, and meet locals.",
            ("family", "beach"): "Build sandcastles, play beach volleyball, visit aquariums, and take boat tours.",
            ("family", "city"): "Visit zoos, interactive museums, amusement parks, and take family-friendly food tours.",
        }
        
        key = (traveler_type.lower(), destination_type.lower())
        recommendation = activities.get(key, "Explore local attractions, try local cuisine, and enjoy the scenery!")
        
        return f"Activities for {traveler_type} travelers in {destination_type}: {recommendation}"


class SupportKnowledgeRetriever(Tool):
    name = "support_knowledge_retriever"
    description = """Searches company support documentation including setup guides, 
    troubleshooting, billing, and feature explanations."""
    
    inputs = {
        "query": {
            "type": "string",
            "description": "Customer support query about product features, issues, or billing",
        }
    }
    output_type = "string"

    def __init__(self, docs, **kwargs):
        super().__init__(**kwargs)
        self.retriever = BM25Retriever.from_documents(docs, k=4)

    def forward(self, query: str) -> str:
        assert isinstance(query, str), "Query must be a string"
        
        docs = self.retriever.invoke(query)
        return "\nRelevant Support Articles:\n" + "".join(
            [
                f"\n\n===== Article {str(i+1)} =====\n" + doc.page_content
                for i, doc in enumerate(docs)
            ]
        )


# Realistic SaaS support knowledge base
support_articles = [
    {
        "text": """Setting Up Single Sign-On (SSO) with SAML 2.0
Prerequisites: Enterprise plan, Admin permissions
Steps:
1. Navigate to Settings > Security > SSO Configuration
2. Select SAML 2.0 from authentication methods
3. Upload your Identity Provider (IdP) metadata XML file
4. Copy the ACS URL and Entity ID from our platform
5. Configure these values in your IdP (Okta, Azure AD, etc.)
6. Enable 'Enforce SSO for all users' if desired
7. Test with a non-admin account before enforcing

Common Issues:
- Clock skew errors: Ensure IdP and our servers are time-synced (NTP)
- Assertion errors: Verify attribute mappings (email, firstName, lastName)
- Login loops: Check redirect URLs match exactly (case-sensitive)

Support Contact: enterprise-support@company.com""",
        "source": "KB-AUTH-001"
    },
    {
        "text": """Billing: Understanding Your Invoice
Invoice Components:
- Base Subscription: Monthly/Annual plan cost (Pro: $49/user, Enterprise: Custom)
- Active Users: Charged per active user each billing cycle
- Overage Charges: Additional usage beyond plan limits
  * API calls: $0.001 per call over 100k/month
  * Storage: $0.50/GB over 100GB
  * Bandwidth: $0.10/GB over 1TB

Payment Methods: Credit card, ACH, wire transfer (Enterprise only)
Billing Cycle: Charges appear 1-3 days before renewal date

Failed Payments:
- Auto-retry: Attempted 3 times over 7 days
- Grace period: 14 days before service suspension
- Update payment: Settings > Billing > Payment Methods

Refund Policy: Pro-rated refunds within 30 days of upgrade/downgrade""",
        "source": "KB-BILL-005"
    },
    {
        "text": """Troubleshooting: Email Notifications Not Received
Step 1: Check Notification Settings
- Go to Profile > Notifications
- Verify email address is correct and verified
- Enable desired notification types

Step 2: Check Spam/Junk Folder
- Look for emails from notifications@company.com
- Add to safe senders list
- Check email filtering rules

Step 3: Email Delivery Issues
- Corporate firewalls may block our IPs
- Whitelist IP range: 192.168.10.0/24
- Add SPF record: v=spf1 include:company.com ~all

Step 4: Check Activity Log
- Settings > Activity > Notifications Sent
- Verify notifications were triggered
- Check delivery status

Still not working?
Contact support with:
- Your email address
- Screenshot of notification settings
- Email headers if received in spam""",
        "source": "KB-NOTIF-012"
    },
    {
        "text": """API Rate Limiting and Best Practices
Rate Limits by Plan:
- Free: 1,000 requests/hour
- Pro: 10,000 requests/hour
- Enterprise: 100,000 requests/hour (customizable)

Rate Limit Headers:
X-RateLimit-Limit: Total requests allowed
X-RateLimit-Remaining: Requests left in window
X-RateLimit-Reset: Unix timestamp when limit resets

HTTP 429 Response:
{
  "error": "rate_limit_exceeded",
  "message": "Rate limit exceeded. Try again in 45 seconds.",
  "retry_after": 45
}

Best Practices:
1. Implement exponential backoff (start with 1s, double each retry)
2. Cache responses when possible (use ETags)
3. Batch requests using our bulk endpoints
4. Use webhooks instead of polling
5. Monitor X-RateLimit-Remaining header

Need higher limits? Contact sales for Enterprise plan.""",
        "source": "KB-API-008"
    },
    {
        "text": """Data Export: Downloading Your Complete Data
Available Formats: CSV, JSON, Excel (XLSX)

Export Methods:
1. Manual Export (UI):
   - Settings > Data & Privacy > Export Data
   - Select data types (users, projects, activity logs)
   - Choose format and date range
   - Receive download link via email (valid 48 hours)

2. API Export:
   GET /api/v2/exports
   POST /api/v2/exports with parameters:
   {
     "data_types": ["users", "projects"],
     "format": "json",
     "date_from": "2024-01-01",
     "date_to": "2024-12-31"
   }

Large Exports:
- Files > 2GB split into multiple archives
- Processing time: 5-60 minutes depending on data volume
- Email notification when ready

Data Retention: Exports available for 7 days after generation
GDPR Compliance: Request full data deletion via support ticket""",
        "source": "KB-DATA-015"
    },
    {
        "text": """Integrations: Connecting with Slack
Setup Steps:
1. Go to Settings > Integrations > Slack
2. Click 'Connect to Slack'
3. Select Slack workspace and authorize
4. Choose notification channels:
   - #general for team updates
   - #alerts for system notifications
   - DMs for personal mentions

Available Commands:
/task create [description] - Create new task
/task list - Show my open tasks
/task complete [id] - Mark task as done
/project status [name] - Get project overview

Notification Types:
- New task assignments
- Project milestones reached
- System maintenance alerts
- Daily digest summaries (configurable time)

Troubleshooting:
- Commands not working: Re-authorize the app
- Missing notifications: Check Slack channel settings
- Duplicate messages: Verify only one bot is installed

Disconnect: Settings > Integrations > Slack > Disconnect""",
        "source": "KB-INT-022"
    },
    {
        "text": """Security: Two-Factor Authentication (2FA) Setup
Why Enable 2FA?
Protects against: Password theft, phishing attacks, unauthorized access
Required for: Enterprise accounts (mandatory), PCI compliance

Setup Methods:
1. Authenticator App (Recommended):
   - Download Google Authenticator or Authy
   - Settings > Security > Enable 2FA
   - Scan QR code with app
   - Enter 6-digit code to verify
   - Save backup codes in secure location

2. SMS Authentication:
   - Settings > Security > Enable 2FA
   - Select SMS option
   - Enter phone number (must be verified)
   - Receive code via text message

Recovery Options:
- Backup codes: 10 single-use codes (print and store securely)
- Account recovery: Contact support with identity verification
- Emergency access: Designated team member can grant temporary access

Lost Access?
Email: security@company.com with:
- Government-issued ID
- Recent invoice or payment confirmation
- Detailed account information""",
        "source": "KB-SEC-018"
    },
    {
        "text": """Performance: Application Running Slowly
Quick Fixes:
1. Clear browser cache and cookies
2. Disable browser extensions temporarily
3. Try incognito/private browsing mode
4. Update to latest browser version

Browser Requirements:
- Chrome 90+, Firefox 88+, Safari 14+, Edge 90+
- JavaScript must be enabled
- Cookies must be allowed for our domain
- Pop-up blocker disabled for our site

System Performance:
- Minimum RAM: 4GB (8GB recommended)
- Internet speed: 5 Mbps download (25+ Mbps optimal)
- Close unused tabs (each tab uses ~100-300MB RAM)

Specific Issues:
- Slow loading: Check network throttling in DevTools
- Delayed updates: Verify WebSocket connection (Status indicator)
- Stuck spinners: Check console for JavaScript errors

Advanced Diagnostics:
1. Open browser DevTools (F12)
2. Go to Network tab
3. Reload page (Ctrl+R)
4. Screenshot slow requests (>2 seconds)
5. Send to support: performance@company.com

Check Status Page: status.company.com for ongoing incidents""",
        "source": "KB-PERF-025"
    }
]


source_docs = [Document(page_content=doc["text"], metadata={"source": doc["source"]}) for doc in support_articles]
# Split documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True,
    strip_whitespace=True,
    separators=["\n\n", "\n", ".", " ", ""],
)
docs_processed = text_splitter.split_documents(source_docs)

# Create retriever tool
support_retriever = SupportKnowledgeRetriever(docs_processed)




# web search tools
duckduckgo_tool = DuckDuckGoSearchTool()
duckduckgo_tool.name = "duckduckgo_search"
tools_list = [get_current_time, VisitWebpageTool(), ActivityRecommenderTool(), support_retriever, estimate_budget, generate_packing_list, FinalAnswerTool(), duckduckgo_tool]

if os.getenv("SERPAPI_API_KEY"):  # GoogleSearchTool fails at startup without it
    google_tool = GoogleSearchTool()
    google_tool.name = "google_search"
    tools_list.append(google_tool)
if split_address is not None:
    tools_list.append(split_address)

# Model
model = OpenAIModel(
    model_id="gpt-oss:120b-cloud",
    api_base="http://localhost:11434/v1",
    api_key=os.getenv("CLOUD_API_KEY", "ollama"),
)

# Agent Initialization
code_agent = CodeAgent(
    model=model,
    tools=tools_list,
    verbosity_level=2
)

tool_agent = ToolCallingAgent(
    model=model,
    tools=tools_list,
    verbosity_level=1
)


# Using created agents
response = tool_agent.run(
    "Search contact details of the 'manickpur police station Vasai Mumbai contact', just give the details in a proper json format"
)

print('======================================')
console.print(Markdown(response))

