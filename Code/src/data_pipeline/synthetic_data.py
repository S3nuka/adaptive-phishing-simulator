"""
============================================================
Adaptive Phishing Simulator - Synthetic Data Generator
============================================================
Generates mock Enron (legitimate) and Phishing-Pot (malicious)
email datasets so the system can run end-to-end immediately
without downloading real corpora.

Usage:
    python -m src.data_pipeline.synthetic_data
"""

import json
import os
import sys

# Add project root to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import (
    DATA_PROCESSED_DIR,
    ENRON_SYNTHETIC_PATH,
    PHISH_SYNTHETIC_PATH,
)


# ==============================================================
# Legitimate Corporate Emails (Enron-style)
# ==============================================================
ENRON_TEMPLATES = [
    # --- HR / People Operations ---
    {
        "id": "enron_001",
        "from": "sarah.johnson@enron.com",
        "to": "all-staff@enron.com",
        "subject": "Updated PTO Policy - Effective March 1st",
        "body": "Dear Team,\n\nPlease be advised that our Paid Time Off policy has been updated effective March 1st. Key changes include an increase in annual PTO days from 15 to 18 for employees with 3+ years of tenure. The full policy document is available on the HR SharePoint portal.\n\nPlease review and acknowledge by end of business Friday.\n\nBest regards,\nSarah Johnson\nVP, Human Resources",
        "department": "HR",
        "type": "legitimate"
    },
    {
        "id": "enron_002",
        "from": "mike.chen@enron.com",
        "to": "engineering-team@enron.com",
        "subject": "Q4 Performance Review Schedule",
        "body": "Hi Engineering Team,\n\nQ4 performance reviews are scheduled for the week of December 12th. Your manager will reach out to confirm your individual time slot. Please have your self-assessment completed in Workday before December 8th.\n\nReminder: Self-assessments should include at least 3 specific accomplishments and 2 growth areas.\n\nThanks,\nMike Chen\nEngineering Manager",
        "department": "Engineering",
        "type": "legitimate"
    },
    {
        "id": "enron_003",
        "from": "lisa.park@enron.com",
        "to": "new-hires-jan@enron.com",
        "subject": "Welcome to Enron - Onboarding Schedule",
        "body": "Welcome aboard!\n\nWe're thrilled to have you join the team. Your first-week onboarding schedule is attached. Please arrive at the main lobby at 9:00 AM on Monday, January 8th. Bring a valid photo ID for your badge.\n\nDay 1: Orientation & IT Setup\nDay 2: Department Introductions\nDay 3-5: Role-specific training\n\nLooking forward to meeting you!\n\nLisa Park\nOnboarding Coordinator",
        "department": "HR",
        "type": "legitimate"
    },
    # --- Finance / Accounting ---
    {
        "id": "enron_004",
        "from": "david.wells@enron.com",
        "to": "dept-heads@enron.com",
        "subject": "FY2025 Budget Submission Deadline - December 15",
        "body": "Department Heads,\n\nThis is a reminder that FY2025 budget proposals are due by December 15th. Please submit your completed Excel templates to the Finance shared drive (Finance > Budgets > FY2025).\n\nEnsure all line items include justification notes. Capital expenditure requests over $50,000 require VP-level sign-off.\n\nRegards,\nDavid Wells\nSenior Financial Analyst",
        "department": "Finance",
        "type": "legitimate"
    },
    {
        "id": "enron_005",
        "from": "rachel.kumar@enron.com",
        "to": "all-employees@enron.com",
        "subject": "Expense Report Reminder - November Submissions",
        "body": "Hello Everyone,\n\nNovember expense reports must be submitted through Concur by December 5th. Late submissions may delay reimbursement to the next pay cycle.\n\nReminder: All receipts over $25 must be attached as scanned PDFs. Mileage claims should use the current IRS rate of $0.67/mile.\n\nQuestions? Contact the Finance helpdesk at ext. 4422.\n\nRachel Kumar\nAccounts Payable",
        "department": "Finance",
        "type": "legitimate"
    },
    {
        "id": "enron_006",
        "from": "james.mitchell@enron.com",
        "to": "executive-team@enron.com",
        "subject": "Monthly Revenue Report - October 2024",
        "body": "Executive Team,\n\nPlease find the October revenue report attached. Highlights:\n\n- Total Revenue: $142.3M (+8.2% YoY)\n- Gross Margin: 34.7% (up from 32.1%)\n- Net New Customers: 847\n- Churn Rate: 1.8% (down from 2.3%)\n\nWe'll discuss these figures in Thursday's leadership meeting.\n\nJames Mitchell\nCFO",
        "department": "Finance",
        "type": "legitimate"
    },
    # --- IT / Technology ---
    {
        "id": "enron_007",
        "from": "it-support@enron.com",
        "to": "all-staff@enron.com",
        "subject": "Scheduled Network Maintenance - Saturday Dec 14",
        "body": "Dear Staff,\n\nOur IT team will be performing scheduled network maintenance this Saturday, December 14th, from 10:00 PM to 6:00 AM EST. During this window:\n\n- VPN access may be intermittent\n- Email delivery may be delayed by up to 30 minutes\n- The internal wiki will be offline\n\nNo action is required on your part. If you experience issues after the maintenance window, please submit a ticket via ServiceNow.\n\nIT Operations Team",
        "department": "IT",
        "type": "legitimate"
    },
    {
        "id": "enron_008",
        "from": "security-team@enron.com",
        "to": "all-employees@enron.com",
        "subject": "Mandatory: Password Rotation Reminder",
        "body": "All Employees,\n\nAs part of our quarterly security policy, all Active Directory passwords must be rotated by December 20th. Passwords must meet the following criteria:\n\n- Minimum 14 characters\n- At least 1 uppercase, 1 lowercase, 1 number, 1 special character\n- Cannot reuse the last 12 passwords\n\nTo change your password, press Ctrl+Alt+Delete and select 'Change Password', or visit the self-service portal at password.enron.internal.\n\nInformation Security Team",
        "department": "IT",
        "type": "legitimate"
    },
    {
        "id": "enron_009",
        "from": "tom.harris@enron.com",
        "to": "dev-team@enron.com",
        "subject": "New CI/CD Pipeline - Migration Timeline",
        "body": "Dev Team,\n\nWe're migrating from Jenkins to GitHub Actions starting January 6th. The migration will be phased:\n\nPhase 1 (Jan 6-10): Frontend repos\nPhase 2 (Jan 13-17): Backend services\nPhase 3 (Jan 20-24): Data pipelines\n\nPlease review the migration guide on Confluence and update your .yml configs accordingly. Drop-in office hours are available Tuesdays 2-4 PM in Room 3B.\n\nTom Harris\nDevOps Lead",
        "department": "IT",
        "type": "legitimate"
    },
    # --- Legal / Compliance ---
    {
        "id": "enron_010",
        "from": "legal-compliance@enron.com",
        "to": "all-employees@enron.com",
        "subject": "Annual Compliance Training - Due January 31",
        "body": "Dear Colleagues,\n\nYour annual compliance training modules are now available in the Learning Management System (LMS). You must complete the following by January 31st:\n\n1. Anti-Corruption & Bribery (45 min)\n2. Data Privacy & GDPR (30 min)\n3. Insider Trading Prevention (20 min)\n4. Code of Conduct Acknowledgment (10 min)\n\nFailure to complete by the deadline may result in system access restrictions.\n\nLegal & Compliance Department",
        "department": "Legal",
        "type": "legitimate"
    },
    {
        "id": "enron_011",
        "from": "patricia.wong@enron.com",
        "to": "managers@enron.com",
        "subject": "Updated NDA Template - Vendor Agreements",
        "body": "Managers,\n\nThe Legal team has updated our standard NDA template for vendor agreements. The new version (v3.2) includes revised data handling clauses aligned with recent regulatory changes.\n\nPlease use the updated template for all new vendor engagements effective immediately. The template is available on SharePoint under Legal > Templates > NDAs.\n\nIf you have active negotiations using the old template, please contact me for guidance.\n\nPatricia Wong\nAssociate General Counsel",
        "department": "Legal",
        "type": "legitimate"
    },
    # --- Management / Leadership ---
    {
        "id": "enron_012",
        "from": "ceo@enron.com",
        "to": "all-employees@enron.com",
        "subject": "Town Hall - Thursday at 3 PM",
        "body": "Team,\n\nI'm looking forward to our quarterly Town Hall this Thursday at 3:00 PM in the main auditorium (also available via Zoom for remote staff).\n\nAgenda:\n- Q3 Results & Q4 Outlook\n- New Product Launch Update\n- Employee Recognition Awards\n- Open Q&A (submit questions via Slido)\n\nLet's come together and celebrate our achievements this quarter.\n\nBest,\nRobert Crane\nCEO",
        "department": "Executive",
        "type": "legitimate"
    },
    {
        "id": "enron_013",
        "from": "anna.richards@enron.com",
        "to": "project-alpha@enron.com",
        "subject": "Project Alpha - Status Update & Next Steps",
        "body": "Team Alpha,\n\nGreat progress this sprint! Here's where we stand:\n\n✅ Completed: API integration with payment gateway\n✅ Completed: Load testing (passed 10K concurrent users)\n🔄 In Progress: Mobile responsive UI fixes\n📋 Next Sprint: User acceptance testing\n\nBlockers: We're waiting on the design team for the updated checkout flow mockups. @design-team, can we have these by Wednesday?\n\nAnna Richards\nProject Manager",
        "department": "Management",
        "type": "legitimate"
    },
    # --- Operations ---
    {
        "id": "enron_014",
        "from": "facilities@enron.com",
        "to": "houston-office@enron.com",
        "subject": "Office Renovation - Floor 3 Closure",
        "body": "Houston Office Staff,\n\nFloor 3 will be closed for renovation from January 13-24. Teams on Floor 3 have been assigned temporary workstations:\n\n- Marketing: Floor 5, Section B\n- Sales Ops: Floor 2, Section D\n- Analytics: Floor 4, Section A\n\nPlease pack personal items from your desks by EOD January 10th. IT will handle equipment relocation.\n\nFacilities Management",
        "department": "Operations",
        "type": "legitimate"
    },
    {
        "id": "enron_015",
        "from": "procurement@enron.com",
        "to": "dept-admins@enron.com",
        "subject": "Office Supply Order - Q1 2025",
        "body": "Department Admins,\n\nThe Q1 2025 office supply order is being compiled. Please submit your department's requirements through the procurement portal by December 18th.\n\nBudget cap per department: $2,500\nDelivery expected: January 6-8\n\nNote: Ergonomic equipment (standing desks, chairs) must be requested through a separate HR wellness form.\n\nProcurement Team",
        "department": "Operations",
        "type": "legitimate"
    },
    # --- Additional variety ---
    {
        "id": "enron_016",
        "from": "wellness@enron.com",
        "to": "all-staff@enron.com",
        "subject": "Flu Shot Clinic - December 10-11",
        "body": "Team,\n\nFree flu shots will be available in the first-floor wellness center on December 10-11, from 9 AM to 4 PM. No appointment necessary. Please bring your employee badge.\n\nThe shots are provided through our partnership with CareFirst and are covered under all company health plans.\n\nStay healthy!\nWellness Committee",
        "department": "HR",
        "type": "legitimate"
    },
    {
        "id": "enron_017",
        "from": "marketing@enron.com",
        "to": "content-team@enron.com",
        "subject": "Blog Post Calendar - January Topics",
        "body": "Content Team,\n\nHere's the January blog calendar. Please claim your preferred topics by Friday:\n\nWeek 1: \"2025 Energy Market Predictions\" (thought leadership)\nWeek 2: \"Customer Spotlight: Midwest Utilities\" (case study)\nWeek 3: \"Our Sustainability Roadmap\" (corporate narrative)\nWeek 4: \"Tech Stack Deep Dive: Our ML Platform\" (engineering)\n\nDrafts are due 5 business days before publish date. Use the shared Google Docs folder.\n\nMarketing Content Team",
        "department": "Marketing",
        "type": "legitimate"
    },
    {
        "id": "enron_018",
        "from": "training@enron.com",
        "to": "engineering-team@enron.com",
        "subject": "AWS Certification - Company-Sponsored Program",
        "body": "Engineers,\n\nWe're excited to announce a company-sponsored AWS certification program! The company will cover:\n\n- Exam fees (up to 2 attempts)\n- Access to A Cloud Guru training platform\n- $500 bonus upon passing\n\nEligible certifications: Solutions Architect, Developer Associate, SysOps Admin.\n\nSign up through the LMS by January 15th. Cohort starts February 1st.\n\nProfessional Development Team",
        "department": "Training",
        "type": "legitimate"
    },
    {
        "id": "enron_019",
        "from": "data-governance@enron.com",
        "to": "data-stewards@enron.com",
        "subject": "Data Classification Policy Update",
        "body": "Data Stewards,\n\nThe data classification framework has been updated to align with ISO 27001 requirements. Key changes:\n\n- New tier: 'Restricted-Regulatory' for data subject to specific compliance mandates\n- PII handling procedures now require encryption at rest AND in transit\n- Quarterly data inventory audits are now mandatory\n\nTraining on the new framework will be held January 9th at 2 PM via Teams.\n\nData Governance Office",
        "department": "IT",
        "type": "legitimate"
    },
    {
        "id": "enron_020",
        "from": "events@enron.com",
        "to": "all-employees@enron.com",
        "subject": "Holiday Party - December 20th RSVP",
        "body": "Everyone,\n\nJoin us for the annual holiday celebration on December 20th at The Grand Ballroom, 6:00 PM - 10:00 PM!\n\nDinner, drinks, live music, and the legendary ugly sweater contest await. Plus-ones are welcome.\n\nPlease RSVP by December 13th via the link on the intranet (Events > Holiday Party 2024).\n\nDietary restrictions? Note them in the RSVP form.\n\nSee you there!\nEvents Committee",
        "department": "Social",
        "type": "legitimate"
    },
    # --- More technical/operational ---
    {
        "id": "enron_021",
        "from": "sre-team@enron.com",
        "to": "engineering@enron.com",
        "subject": "Post-Mortem: November 28th API Outage",
        "body": "Engineering Team,\n\nThe post-mortem for the November 28th API outage (duration: 47 minutes) is now published on Confluence.\n\nRoot Cause: A misconfigured auto-scaling policy caused the primary database connection pool to exhaust during a traffic spike.\n\nAction Items:\n1. Implement connection pool monitoring alerts (Owner: SRE, ETA: Dec 6)\n2. Add circuit breaker pattern to API gateway (Owner: Platform, ETA: Dec 13)\n3. Update runbook with new escalation procedures (Owner: On-call, ETA: Dec 4)\n\nSRE Team",
        "department": "Engineering",
        "type": "legitimate"
    },
    {
        "id": "enron_022",
        "from": "product@enron.com",
        "to": "product-engineering@enron.com",
        "subject": "Feature Flag Cleanup Sprint",
        "body": "Team,\n\nWe have 47 stale feature flags in LaunchDarkly that haven't been toggled in 90+ days. Let's clean these up next sprint.\n\nI've created a Jira epic (PROD-4521) with individual tickets for each flag. Please review and claim tickets for flags owned by your team.\n\nDeadline: All stale flags removed by December 20th.\n\nProduct Engineering",
        "department": "Engineering",
        "type": "legitimate"
    },
    {
        "id": "enron_023",
        "from": "vendor-management@enron.com",
        "to": "procurement-team@enron.com",
        "subject": "Contract Renewal: Salesforce Enterprise License",
        "body": "Procurement Team,\n\nOur Salesforce Enterprise license is up for renewal on January 31st. Current terms:\n\n- 500 seats @ $150/user/month\n- Total annual: $900,000\n- 3-year commitment discount: 15%\n\nThe vendor has proposed a 5% increase. I recommend we negotiate using our usage data (only 380 active users) to right-size the seat count first.\n\nLet's discuss in Wednesday's procurement meeting.\n\nVendor Management",
        "department": "Finance",
        "type": "legitimate"
    },
    {
        "id": "enron_024",
        "from": "research@enron.com",
        "to": "data-science@enron.com",
        "subject": "New Dataset Available: EIA Natural Gas Forecasts",
        "body": "Data Science Team,\n\nThe latest EIA natural gas price forecast dataset (Q1 2025) has been loaded into our Snowflake warehouse. Schema: analytics.raw.eia_ng_forecast_2025q1\n\nKey fields: date, region, spot_price, futures_30d, futures_90d, supply_estimate, demand_forecast\n\nThis should be useful for the price prediction model refresh. Let me know if you need additional granularity.\n\nResearch & Analytics",
        "department": "Research",
        "type": "legitimate"
    },
    {
        "id": "enron_025",
        "from": "safety@enron.com",
        "to": "field-operations@enron.com",
        "subject": "Safety Alert: Winter Weather Protocols",
        "body": "Field Operations,\n\nWith winter weather approaching, please review the updated cold weather safety protocols:\n\n1. All outdoor inspections require buddy system when temp < 20°F\n2. Heated break shelters must be within 500ft of any work site\n3. PPE check: insulated gloves, hard hat liners, and traction cleats are mandatory\n4. Report any ice accumulation on access roads immediately\n\nSafety briefing: Monday at 7 AM, all field sites.\n\nSafety Department",
        "department": "Operations",
        "type": "legitimate"
    },
    # --- Casual / internal ---
    {
        "id": "enron_026",
        "from": "john.baker@enron.com",
        "to": "lunch-club@enron.com",
        "subject": "Lunch Run - Thai Place?",
        "body": "Hey everyone,\n\nAnyone up for Thai food today? The new place on Main Street has great reviews. I'm thinking of ordering around 11:30.\n\nMenu is here (check the intranet bulletin board). Reply with your order if you want in.\n\nJohn",
        "department": "Social",
        "type": "legitimate"
    },
    {
        "id": "enron_027",
        "from": "amy.foster@enron.com",
        "to": "book-club@enron.com",
        "subject": "December Book Club Pick",
        "body": "Book Club Friends,\n\nOur December pick is 'Project Hail Mary' by Andy Weir! Discussion is scheduled for December 18th at noon in the café.\n\nBring your lunch and your hot takes. Last month's discussion on 'Dune' was fantastic.\n\nHappy reading!\nAmy",
        "department": "Social",
        "type": "legitimate"
    },
    {
        "id": "enron_028",
        "from": "benefits@enron.com",
        "to": "all-employees@enron.com",
        "subject": "Open Enrollment Deadline - December 8th",
        "body": "All Employees,\n\nThis is your final reminder that Open Enrollment for 2025 benefits closes December 8th at 11:59 PM EST.\n\nChanges include:\n- New vision plan option (VSP Choice)\n- HSA contribution limit increased to $4,150 (individual)\n- Added fertility benefits coverage\n\nLog into Workday > Benefits to review and confirm your elections. If you take no action, your current selections will roll over.\n\nBenefits Team",
        "department": "HR",
        "type": "legitimate"
    },
    {
        "id": "enron_029",
        "from": "ciso@enron.com",
        "to": "all-staff@enron.com",
        "subject": "Security Reminder: Phishing Awareness",
        "body": "Team,\n\nA quick reminder about phishing best practices:\n\n1. Always verify the sender's email address\n2. Hover over links before clicking\n3. Be suspicious of urgent requests for credentials\n4. Report suspicious emails using the 'Report Phish' button in Outlook\n5. When in doubt, contact the Security Operations Center at security@enron.com\n\nWe've seen an uptick in sophisticated phishing attempts targeting our industry. Stay vigilant.\n\nChief Information Security Officer",
        "department": "Security",
        "type": "legitimate"
    },
    {
        "id": "enron_030",
        "from": "intern-program@enron.com",
        "to": "hiring-managers@enron.com",
        "subject": "Summer 2025 Internship Program - Headcount Request",
        "body": "Hiring Managers,\n\nIt's time to submit headcount requests for the Summer 2025 internship program. Key dates:\n\n- Headcount requests due: January 10\n- Campus recruiting: February-March\n- Offers extended: April 1\n- Internship dates: June 2 - August 8 (10 weeks)\n\nEach intern requires a designated mentor and a defined project scope. Please submit requests through Greenhouse.\n\nUniversity Relations",
        "department": "HR",
        "type": "legitimate"
    },
    # --- 20 more to reach 50 ---
    {
        "id": "enron_031",
        "from": "treasury@enron.com",
        "to": "finance-team@enron.com",
        "subject": "Wire Transfer Approval Process Update",
        "body": "Finance Team,\n\nEffective January 1st, all wire transfers exceeding $25,000 will require dual authorization. The updated workflow:\n\n1. Initiator submits request in SAP\n2. First approver: Department Head\n3. Second approver: Treasury Manager (for amounts >$25K)\n4. Wire executed within 2 business days\n\nThis change aligns with our updated internal controls framework.\n\nTreasury Department",
        "department": "Finance",
        "type": "legitimate"
    },
    {
        "id": "enron_032",
        "from": "quality@enron.com",
        "to": "operations-team@enron.com",
        "subject": "ISO 9001 Audit Results",
        "body": "Operations Team,\n\nI'm pleased to share that we passed our ISO 9001 surveillance audit with zero major findings! The auditor noted two minor observations:\n\n1. Document revision dates missing on 3 SOPs in the Houston plant\n2. Calibration records for 2 instruments were filed incorrectly\n\nCorrective actions are due by January 15th. Responsible parties have been notified.\n\nCongratulations to the entire operations team!\n\nQuality Assurance",
        "department": "Operations",
        "type": "legitimate"
    },
    {
        "id": "enron_033",
        "from": "corp-comms@enron.com",
        "to": "all-employees@enron.com",
        "subject": "Press Release: Q3 Earnings Announcement",
        "body": "All Employees,\n\nAs a reminder, our Q3 earnings will be publicly announced tomorrow at 8:00 AM EST. Until the announcement:\n\n- Do not discuss financial results with external parties\n- Redirect all media inquiries to the Communications team\n- Social media posts about company financials are prohibited\n\nThe earnings call will be webcast; link available on the investor relations page.\n\nCorporate Communications",
        "department": "Communications",
        "type": "legitimate"
    },
    {
        "id": "enron_034",
        "from": "disaster-recovery@enron.com",
        "to": "it-team@enron.com",
        "subject": "DR Drill Scheduled - January 18",
        "body": "IT Team,\n\nOur annual disaster recovery drill is scheduled for Saturday, January 18th, from 6 AM to 2 PM EST.\n\nScenario: Primary data center failure (simulated)\nObjective: Achieve full failover to DR site within 4-hour RTO\n\nParticipants:\n- Infrastructure: Lead failover procedures\n- DBA: Validate database replication\n- AppDev: Confirm application health checks\n- Security: Monitor for anomalies during transition\n\nParticipation is mandatory for on-call engineers.\n\nDisaster Recovery Team",
        "department": "IT",
        "type": "legitimate"
    },
    {
        "id": "enron_035",
        "from": "esg@enron.com",
        "to": "sustainability-committee@enron.com",
        "subject": "Carbon Offset Program - Q4 Report",
        "body": "Sustainability Committee,\n\nQ4 carbon offset report is attached. Summary:\n\n- Total emissions: 12,400 metric tons CO2e (down 8% QoQ)\n- Offsets purchased: 15,000 metric tons (net negative!)\n- Renewable energy procurement: 42% of total consumption\n- Employee commute reduction: 15% via hybrid work program\n\nWe're on track to meet our 2025 net-zero commitment.\n\nESG & Sustainability Team",
        "department": "ESG",
        "type": "legitimate"
    },
    {
        "id": "enron_036",
        "from": "helpdesk@enron.com",
        "to": "all-staff@enron.com",
        "subject": "Microsoft Teams Update - New Features",
        "body": "Hi Everyone,\n\nMicrosoft Teams has been updated to the latest version. New features include:\n\n- AI-powered meeting summaries (auto-generated after each call)\n- Improved screen sharing with annotation tools\n- New emoji reactions in chat\n- Better integration with SharePoint file sharing\n\nThe update will auto-install overnight. No action needed from your end.\n\nIT Helpdesk",
        "department": "IT",
        "type": "legitimate"
    },
    {
        "id": "enron_037",
        "from": "payroll@enron.com",
        "to": "all-employees@enron.com",
        "subject": "Year-End Payroll: W-2 Distribution Timeline",
        "body": "All Employees,\n\nYour 2024 W-2 forms will be available electronically via Workday by January 20, 2025. Paper copies will be mailed by January 31st to your address on file.\n\nPlease verify your mailing address in Workday before January 10th. If you've recently moved, update your address immediately to avoid delays.\n\nFor questions, contact payroll@enron.com or ext. 3301.\n\nPayroll Department",
        "department": "Finance",
        "type": "legitimate"
    },
    {
        "id": "enron_038",
        "from": "innovation-lab@enron.com",
        "to": "engineering@enron.com",
        "subject": "Hackathon 2025 - Registration Open",
        "body": "Engineers!\n\nThe annual Enron Hackathon is back! This year's theme: 'AI for Energy Efficiency'\n\nDates: January 24-26 (Friday evening to Sunday afternoon)\nPrizes: 1st place $5,000, 2nd place $3,000, 3rd place $1,500\nTeam size: 2-5 members\n\nPast winning projects have been fast-tracked to production. This is your chance to build something real!\n\nRegister your team on the Innovation Lab portal by January 17th.\n\nInnovation Lab",
        "department": "Engineering",
        "type": "legitimate"
    },
    {
        "id": "enron_039",
        "from": "travel@enron.com",
        "to": "frequent-travelers@enron.com",
        "subject": "Updated Travel Policy - Preferred Hotel Partners",
        "body": "Frequent Travelers,\n\nWe've renegotiated our corporate hotel rates for 2025. New preferred partners:\n\n- Marriott: 25% below BAR (Best Available Rate)\n- Hilton: 22% below BAR\n- IHG: 20% below BAR\n\nAll bookings must go through Concur Travel. Direct bookings at non-preferred hotels require manager pre-approval.\n\nReminder: Economy class is required for flights under 4 hours.\n\nTravel Management",
        "department": "Operations",
        "type": "legitimate"
    },
    {
        "id": "enron_040",
        "from": "mentorship@enron.com",
        "to": "all-employees@enron.com",
        "subject": "2025 Mentorship Program - Applications Open",
        "body": "Team,\n\nApplications for the 2025 Mentorship Program are now open! Whether you want to be a mentor or mentee:\n\nMentors: Share your expertise (2 hours/month commitment)\nMentees: Get guidance from senior leaders across departments\n\nThe program runs February through July. Matching is based on career goals, skills, and interests.\n\nApply through the People & Culture portal by January 12th.\n\nPeople & Culture",
        "department": "HR",
        "type": "legitimate"
    },
    {
        "id": "enron_041",
        "from": "parking@enron.com",
        "to": "houston-employees@enron.com",
        "subject": "Parking Garage Level 3 - Temporarily Closed",
        "body": "Houston Employees,\n\nLevel 3 of the main parking garage will be closed for structural inspection from December 9-13. Please use Levels 1, 2, or the overflow lot during this period.\n\nShuttle service from the overflow lot runs every 10 minutes, 7 AM - 7 PM.\n\nWe apologize for the inconvenience.\n\nFacilities",
        "department": "Operations",
        "type": "legitimate"
    },
    {
        "id": "enron_042",
        "from": "architecture@enron.com",
        "to": "tech-leads@enron.com",
        "subject": "Architecture Review Board - January Schedule",
        "body": "Tech Leads,\n\nThe Architecture Review Board (ARB) January schedule is now posted. Submissions for review:\n\nJan 7: Microservices migration for billing (Team Payments)\nJan 14: New data lake architecture (Team Analytics)\nJan 21: Real-time streaming pipeline (Team IoT)\nJan 28: Mobile app backend redesign (Team Consumer)\n\nPresentation format: 20-min pitch + 10-min Q&A. Submit your architecture decision records (ADRs) 3 days before your slot.\n\nArchitecture Team",
        "department": "Engineering",
        "type": "legitimate"
    },
    {
        "id": "enron_043",
        "from": "dei@enron.com",
        "to": "all-employees@enron.com",
        "subject": "Diversity & Inclusion Speaker Series - January",
        "body": "Everyone,\n\nOur January D&I Speaker Series features Dr. Maya Thompson, author of 'Building Belonging in the Workplace.'\n\nDate: January 16th, 12:00 PM - 1:00 PM\nLocation: Main auditorium + Zoom (hybrid)\nTopic: Creating Psychological Safety in Technical Teams\n\nLunch will be provided for in-person attendees. RSVP on the Events portal.\n\nDiversity, Equity & Inclusion Committee",
        "department": "HR",
        "type": "legitimate"
    },
    {
        "id": "enron_044",
        "from": "audit@enron.com",
        "to": "finance-team@enron.com",
        "subject": "Internal Audit - Accounts Receivable Review",
        "body": "Finance Team,\n\nThe Internal Audit team will be conducting a review of Accounts Receivable processes from January 6-17. We will need:\n\n- Access to the AR aging report (last 12 months)\n- Sample of 50 invoices for testing\n- Documentation of the collections escalation process\n- Bad debt write-off authorization records\n\nPlease designate a point of contact for each area by January 3rd.\n\nInternal Audit Department",
        "department": "Finance",
        "type": "legitimate"
    },
    {
        "id": "enron_045",
        "from": "learning@enron.com",
        "to": "all-managers@enron.com",
        "subject": "New Manager Training Cohort - February Start",
        "body": "Managers,\n\nWe're launching a new cohort of our Manager Excellence Program in February. This 8-week program covers:\n\nWeek 1-2: Setting expectations & giving feedback\nWeek 3-4: Conflict resolution & difficult conversations\nWeek 5-6: Performance management best practices\nWeek 7-8: Building high-performing teams\n\nFormat: 90-minute weekly sessions (Tuesdays, 10 AM) + peer coaching circles\n\nNominate yourself or a new manager on your team via the LMS by January 20th.\n\nLearning & Development",
        "department": "HR",
        "type": "legitimate"
    },
    {
        "id": "enron_046",
        "from": "risk@enron.com",
        "to": "senior-leadership@enron.com",
        "subject": "Enterprise Risk Assessment - Q1 2025 Update",
        "body": "Senior Leadership,\n\nThe Q1 2025 enterprise risk assessment is attached. Top 5 risks:\n\n1. Cybersecurity (Critical) - Increased phishing sophistication\n2. Regulatory Change (High) - Pending EPA emissions standards\n3. Supply Chain (High) - Natural gas pipeline capacity constraints\n4. Talent Retention (Medium) - Competitive market for ML engineers\n5. Market Volatility (Medium) - Energy price fluctuations\n\nMitigation plans for each risk are detailed in the appendix.\n\nEnterprise Risk Management",
        "department": "Risk",
        "type": "legitimate"
    },
    {
        "id": "enron_047",
        "from": "customer-success@enron.com",
        "to": "cs-team@enron.com",
        "subject": "NPS Survey Results - November",
        "body": "Customer Success Team,\n\nNovember NPS results are in:\n\n- Overall NPS: 62 (up from 58 in October)\n- Promoters: 71%\n- Passives: 20%\n- Detractors: 9%\n\nTop praise: \"Responsive support team\" and \"Reliable platform\"\nTop complaint: \"Dashboard loading speed\" and \"Report export limitations\"\n\nLet's address the detractor feedback in our next sprint planning.\n\nCustomer Success",
        "department": "Customer Success",
        "type": "legitimate"
    },
    {
        "id": "enron_048",
        "from": "release-mgmt@enron.com",
        "to": "engineering@enron.com",
        "subject": "Release v4.2.1 - Deployment Window Tonight",
        "body": "Engineering,\n\nRelease v4.2.1 is scheduled for tonight (December 5th) at 11:00 PM EST.\n\nChanges:\n- Fix: Memory leak in report generation service (JIRA-8823)\n- Fix: Timezone display bug in scheduler (JIRA-8901)\n- Feature: CSV export for audit logs (JIRA-8756)\n\nRollback plan is documented in Confluence. On-call engineer: @dev-oncall\n\nMonitoring dashboard: Grafana > Production > Core Services\n\nRelease Management",
        "department": "Engineering",
        "type": "legitimate"
    },
    {
        "id": "enron_049",
        "from": "charity@enron.com",
        "to": "all-employees@enron.com",
        "subject": "Annual Giving Campaign - Goal Update",
        "body": "Team,\n\nIncredible progress on our annual giving campaign!\n\nCurrent total: $127,500 (85% of our $150,000 goal)\nParticipation rate: 62% of employees\nTop contributing department: Engineering ($28,400)\n\nThe company matches all donations dollar-for-dollar. Every contribution makes a difference for the Houston Food Bank and Habitat for Humanity.\n\nCampaign ends December 31st. Donate through the Giving Portal on the intranet.\n\nCommunity Engagement Committee",
        "department": "Social",
        "type": "legitimate"
    },
    {
        "id": "enron_050",
        "from": "board-secretary@enron.com",
        "to": "board-members@enron.com",
        "subject": "Board Meeting Materials - January 15th",
        "body": "Board Members,\n\nMaterials for the January 15th Board meeting have been uploaded to the secure board portal (Diligent). Agenda items:\n\n1. CEO Strategic Update\n2. FY2024 Financial Review\n3. FY2025 Budget Approval\n4. Cybersecurity Risk Briefing\n5. Executive Compensation Review (Executive Session)\n\nPlease review all materials prior to the meeting. RSVPs and dietary preferences are requested by January 8th.\n\nOffice of the Corporate Secretary",
        "department": "Executive",
        "type": "legitimate"
    },
]


# ==============================================================
# Phishing Email Patterns (Phishing-Pot style)
# ==============================================================
PHISH_TEMPLATES = [
    # --- Authority ---
    {
        "id": "phish_001",
        "from": "ceo@enr0n-corp.com",
        "to": "employee@enron.com",
        "subject": "URGENT: Wire Transfer Required Today",
        "body": "I need you to process an urgent wire transfer of $47,500 to a new vendor. I'm in meetings all day and can't call. Please handle this immediately and send confirmation to this email.\n\nThis is time-sensitive and confidential.\n\nRobert Crane\nCEO",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "BEC_wire_fraud",
            "cue_count": 3,
            "cues": ["spoofed_domain_enr0n", "unusual_request", "pressure_to_bypass_process"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    {
        "id": "phish_002",
        "from": "it-security@enron-secure.com",
        "to": "employee@enron.com",
        "subject": "Critical Security Alert: Unauthorized Access Detected",
        "body": "SECURITY ALERT\n\nUnauthorized access to your account was detected from an IP in Eastern Europe. Your account will be locked in 2 hours unless you verify your identity.\n\nClick here to verify: [SAFE_LINK_PLACEHOLDER]\n\nIf you did not initiate this activity, you must verify immediately to prevent data loss.\n\nIT Security Department\nEnron Corporation",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "credential_harvesting",
            "cue_count": 5,
            "cues": ["external_domain", "urgency_timer", "generic_greeting", "threatening_language", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_003",
        "from": "legal-notice@enron-compliance.com",
        "to": "employee@enron.com",
        "subject": "Legal Hold Notice - Immediate Action Required",
        "body": "Dear Employee,\n\nYou have been identified as a custodian in a pending legal matter (Case No. 2024-LH-4891). You are required to preserve all documents and communications related to Project Meridian.\n\nPlease acknowledge receipt by signing the attached legal hold form: [SAFE_LINK_PLACEHOLDER]\n\nFailure to comply may result in legal sanctions.\n\nLegal Department\nEnron Corporation",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "credential_harvesting",
            "cue_count": 2,
            "cues": ["external_domain", "external_link"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    {
        "id": "phish_004",
        "from": "hr-director@enron.com.hr-portal.net",
        "to": "employee@enron.com",
        "subject": "Mandatory: Updated Employment Agreement",
        "body": "Dear Team Member,\n\nAs part of our annual policy refresh, all employees must review and sign the updated employment agreement by December 15th.\n\nPlease log in to the HR portal to review your updated terms: [SAFE_LINK_PLACEHOLDER]\n\nYour access to company systems may be restricted if the agreement is not signed by the deadline.\n\nHuman Resources Department",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "credential_harvesting",
            "cue_count": 2,
            "cues": ["subdomain_spoofing", "system_access_threat"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    # --- Scarcity ---
    {
        "id": "phish_005",
        "from": "benefits@enron-benefits.com",
        "to": "employee@enron.com",
        "subject": "FINAL NOTICE: Benefits Enrollment Closes in 24 Hours",
        "body": "URGENT - FINAL NOTICE\n\nYour 2025 benefits enrollment window closes TOMORROW at 11:59 PM. If you do not make your selections, you will be automatically enrolled in the basic plan with NO dental or vision coverage.\n\nEnroll now: [SAFE_LINK_PLACEHOLDER]\n\nDon't lose your premium benefits package!\n\nBenefits Administration",
        "metadata": {
            "cialdini_principle": "Scarcity",
            "attack_vector": "credential_harvesting",
            "cue_count": 6,
            "cues": ["external_domain", "excessive_urgency", "all_caps", "threatening_consequences", "generic_greeting", "external_link"],
            "nist_level": 2
        },
        "type": "phishing"
    },
    {
        "id": "phish_006",
        "from": "rewards@enron-employee-rewards.com",
        "to": "employee@enron.com",
        "subject": "Your $500 Holiday Bonus - Claim Before Expiry",
        "body": "Congratulations!\n\nYou've been selected for a $500 holiday bonus as part of our Employee Appreciation Program. This offer expires on December 10th.\n\nTo claim your bonus, please verify your direct deposit information: [SAFE_LINK_PLACEHOLDER]\n\nNote: Unclaimed bonuses cannot be reissued.\n\nEmployee Rewards Team",
        "metadata": {
            "cialdini_principle": "Scarcity",
            "attack_vector": "credential_harvesting",
            "cue_count": 7,
            "cues": ["external_domain", "too_good_to_be_true", "urgency", "verify_banking_info", "generic_greeting", "unsolicited_offer", "external_link"],
            "nist_level": 2
        },
        "type": "phishing"
    },
    {
        "id": "phish_007",
        "from": "sharepoint-noreply@enron.com",
        "to": "employee@enron.com",
        "subject": "Document Shared: Q4 Bonus Structure (Expires in 4 hours)",
        "body": "A document has been shared with you via SharePoint:\n\n📄 Q4_Bonus_Structure_Final.xlsx\nShared by: CFO Office\nExpires: Today at 5:00 PM\n\nView Document: [SAFE_LINK_PLACEHOLDER]\n\nThis link will expire and the document will no longer be accessible after the deadline.",
        "metadata": {
            "cialdini_principle": "Scarcity",
            "attack_vector": "credential_harvesting",
            "cue_count": 3,
            "cues": ["link_expiry_pressure", "financial_lure", "external_link"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    {
        "id": "phish_008",
        "from": "parking-admin@enron.com",
        "to": "employee@enron.com",
        "subject": "Last 3 Premium Parking Spots Available - First Come First Served",
        "body": "Hi,\n\nDue to high demand, only 3 premium parking spots remain in the covered garage for Q1 2025. Monthly rate: $75 (50% discount from standard $150).\n\nReserve your spot now before they're gone: [SAFE_LINK_PLACEHOLDER]\n\nPayment will be deducted from your next paycheck upon confirmation.\n\nParking Administration",
        "metadata": {
            "cialdini_principle": "Scarcity",
            "attack_vector": "credential_harvesting",
            "cue_count": 4,
            "cues": ["limited_availability_pressure", "discount_lure", "paycheck_deduction_claim", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    # --- Social Proof ---
    {
        "id": "phish_009",
        "from": "training@enron-learning.com",
        "to": "employee@enron.com",
        "subject": "87% of Your Department Has Completed This Training",
        "body": "Hi there,\n\nYou're one of the few people in your department who hasn't completed the mandatory Q4 cybersecurity training. 87% of your colleagues have already finished.\n\nComplete your training now to stay compliant: [SAFE_LINK_PLACEHOLDER]\n\nCompletion rates are reported to department heads weekly.\n\nLearning & Development",
        "metadata": {
            "cialdini_principle": "Social_Proof",
            "attack_vector": "credential_harvesting",
            "cue_count": 4,
            "cues": ["external_domain", "peer_pressure_tactic", "vague_greeting", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_010",
        "from": "survey@enron-feedback.com",
        "to": "employee@enron.com",
        "subject": "Everyone's Talking About the New Office Layout - Share Your Opinion",
        "body": "We've received 847 responses so far about the proposed office redesign. Your input matters!\n\nTake the 2-minute survey and see how your preferences compare to your colleagues: [SAFE_LINK_PLACEHOLDER]\n\nResults will be shared at next month's Town Hall.\n\nWorkplace Experience Team",
        "metadata": {
            "cialdini_principle": "Social_Proof",
            "attack_vector": "data_harvesting",
            "cue_count": 4,
            "cues": ["external_domain", "social_proof_numbers", "curiosity_lure", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_011",
        "from": "collaboration@teams-enron.com",
        "to": "employee@enron.com",
        "subject": "Your Team Has Moved to a New Collaboration Platform",
        "body": "Hi,\n\nYour team has already migrated to the new collaboration workspace. 12 of your 14 team members are active.\n\nJoin now to avoid missing important discussions and file shares: [SAFE_LINK_PLACEHOLDER]\n\nYou'll need to re-authenticate with your Enron credentials to access the workspace.\n\nIT Migration Team",
        "metadata": {
            "cialdini_principle": "Social_Proof",
            "attack_vector": "credential_harvesting",
            "cue_count": 3,
            "cues": ["external_domain", "re_authenticate_request", "fomo_pressure"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    # --- Reciprocity ---
    {
        "id": "phish_012",
        "from": "gift-cards@enron-rewards.com",
        "to": "employee@enron.com",
        "subject": "Thank You Gift: $25 Amazon Gift Card from Your Manager",
        "body": "Hi!\n\nYour manager has sent you a $25 Amazon gift card as a thank-you for your hard work this quarter!\n\nClaim your gift card: [SAFE_LINK_PLACEHOLDER]\n\nGift cards must be claimed within 7 days or they will be forfeited.\n\nEmployee Recognition Platform",
        "metadata": {
            "cialdini_principle": "Reciprocity",
            "attack_vector": "credential_harvesting",
            "cue_count": 6,
            "cues": ["external_domain", "unsolicited_gift", "claim_urgency", "generic_greeting", "forfeiture_threat", "external_link"],
            "nist_level": 2
        },
        "type": "phishing"
    },
    {
        "id": "phish_013",
        "from": "helpdesk@enron.com",
        "to": "employee@enron.com",
        "subject": "We Fixed Your Reported Issue - Please Confirm",
        "body": "Hello,\n\nThank you for reporting the issue with your email synchronization (Ticket #INC-29441). Our team has applied a fix.\n\nTo confirm the fix is working on your end, please log into the support portal and update the ticket: [SAFE_LINK_PLACEHOLDER]\n\nIf you did not report this issue, please contact the helpdesk immediately.\n\nIT Helpdesk\nEnron Corporation",
        "metadata": {
            "cialdini_principle": "Reciprocity",
            "attack_vector": "credential_harvesting",
            "cue_count": 2,
            "cues": ["fabricated_ticket_reference", "external_link"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    {
        "id": "phish_014",
        "from": "research-team@enron.com",
        "to": "employee@enron.com",
        "subject": "Free LinkedIn Learning Access - Courtesy of L&D",
        "body": "Great news!\n\nAs part of our investment in your professional development, we've secured complimentary LinkedIn Learning licenses for all employees through Q1 2025.\n\nActivate your license here: [SAFE_LINK_PLACEHOLDER]\n\nYou'll have access to 16,000+ courses in technology, business, and creative skills.\n\nLearning & Development Team",
        "metadata": {
            "cialdini_principle": "Reciprocity",
            "attack_vector": "credential_harvesting",
            "cue_count": 2,
            "cues": ["unsolicited_access_offer", "external_link"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    # --- Commitment / Consistency ---
    {
        "id": "phish_015",
        "from": "compliance@enron-compliance-portal.com",
        "to": "employee@enron.com",
        "subject": "Re: Your Compliance Acknowledgment - Step 2 of 3",
        "body": "Dear Employee,\n\nThank you for completing Step 1 of your annual compliance acknowledgment. You're almost done!\n\nStep 2: Verify your identity and department information\nStep 3: Digital signature\n\nContinue your acknowledgment: [SAFE_LINK_PLACEHOLDER]\n\nNote: Incomplete acknowledgments will be flagged in your personnel file.\n\nCompliance Department",
        "metadata": {
            "cialdini_principle": "Commitment",
            "attack_vector": "credential_harvesting",
            "cue_count": 4,
            "cues": ["external_domain", "fake_progress_chain", "personnel_file_threat", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_016",
        "from": "performance@enron.com",
        "to": "employee@enron.com",
        "subject": "Complete Your Self-Assessment (Started Nov 15)",
        "body": "Hi,\n\nOur records show you started your Q4 self-assessment on November 15th but haven't submitted it yet. You're 60% complete.\n\nTo avoid losing your progress, please log in and finish: [SAFE_LINK_PLACEHOLDER]\n\nDeadline: December 8th. Unsubmitted assessments may affect your review rating.\n\nPerformance Management System",
        "metadata": {
            "cialdini_principle": "Commitment",
            "attack_vector": "credential_harvesting",
            "cue_count": 2,
            "cues": ["fabricated_progress_data", "external_link"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    {
        "id": "phish_017",
        "from": "project-lead@enron.com",
        "to": "employee@enron.com",
        "subject": "Following Up: Your Approval on the Vendor Contract",
        "body": "Hi,\n\nJust following up on the vendor contract I sent last week. I noticed you reviewed it (opened 3 times) but haven't signed yet.\n\nThe vendor is waiting on our approval to begin work on January 2nd. Can you please sign at your earliest convenience?\n\nSign here: [SAFE_LINK_PLACEHOLDER]\n\nThanks for your help on this!\n\nProject Lead",
        "metadata": {
            "cialdini_principle": "Commitment",
            "attack_vector": "credential_harvesting",
            "cue_count": 2,
            "cues": ["fabricated_tracking_data", "external_link"],
            "nist_level": 5
        },
        "type": "phishing"
    },
    # --- Liking ---
    {
        "id": "phish_018",
        "from": "colleague-name@enron.com",
        "to": "employee@enron.com",
        "subject": "Hey! Check out these photos from the holiday party",
        "body": "Hey!\n\nI uploaded the photos from Friday's holiday party. You looked great in that ugly sweater! 😄\n\nCheck them out: [SAFE_LINK_PLACEHOLDER]\n\nAlso, are you coming to the New Year's potluck? I'm bringing my famous lasagna.\n\nCheers!",
        "metadata": {
            "cialdini_principle": "Liking",
            "attack_vector": "malware_delivery",
            "cue_count": 2,
            "cues": ["vague_sender_name", "external_link"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    {
        "id": "phish_019",
        "from": "alumni@university-connect.com",
        "to": "employee@enron.com",
        "subject": "Fellow Alum at Enron? Let's Connect!",
        "body": "Hi there!\n\nI noticed we both graduated from the University of Houston and now work at Enron. Small world!\n\nI'm putting together an informal alumni networking group within the company. Would you be interested?\n\nRSVP here: [SAFE_LINK_PLACEHOLDER]\n\nLooking forward to connecting!\n\nJessica Torres\nMarketing Department",
        "metadata": {
            "cialdini_principle": "Liking",
            "attack_vector": "data_harvesting",
            "cue_count": 3,
            "cues": ["external_domain", "unsolicited_social_connection", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_020",
        "from": "team-building@enron.com",
        "to": "employee@enron.com",
        "subject": "Your Team Nominated You for the Spotlight Award!",
        "body": "Congratulations! 🎉\n\nYour team has nominated you for this month's Employee Spotlight Award! Your colleagues highlighted your dedication and teamwork.\n\nTo accept your nomination and write a brief acceptance note, please visit: [SAFE_LINK_PLACEHOLDER]\n\nWinners will be featured in the company newsletter.\n\nEmployee Recognition Committee",
        "metadata": {
            "cialdini_principle": "Liking",
            "attack_vector": "credential_harvesting",
            "cue_count": 2,
            "cues": ["flattery_manipulation", "external_link"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    # --- More phishing variety ---
    {
        "id": "phish_021",
        "from": "admin@enron-webmail.com",
        "to": "employee@enron.com",
        "subject": "Mailbox Storage Full (98%) - Action Required",
        "body": "Your mailbox has reached 98% capacity (4.9 GB / 5.0 GB).\n\nYou will not be able to send or receive emails once the limit is reached. Click below to review and delete old messages, or request additional storage:\n\n[SAFE_LINK_PLACEHOLDER]\n\nWebmail Administration",
        "metadata": {
            "cialdini_principle": "Scarcity",
            "attack_vector": "credential_harvesting",
            "cue_count": 4,
            "cues": ["external_domain", "storage_limit_scare", "generic_sender", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_022",
        "from": "invoices@vendor-payments-enron.com",
        "to": "employee@enron.com",
        "subject": "Invoice #INV-2024-8891 - Payment Overdue",
        "body": "Dear Accounts Payable,\n\nThis is a reminder that Invoice #INV-2024-8891 for $12,750.00 is now 15 days overdue. As per our agreement, a 2% late fee will be applied after 30 days.\n\nPlease review and process payment at your earliest convenience: [SAFE_LINK_PLACEHOLDER]\n\nAttached: Invoice_INV-2024-8891.pdf\n\nBest regards,\nAccounts Receivable\nGlobal Tech Solutions Inc.",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "invoice_fraud",
            "cue_count": 3,
            "cues": ["external_domain", "fake_attachment_reference", "external_link"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    {
        "id": "phish_023",
        "from": "donotreply@enron-sso.com",
        "to": "employee@enron.com",
        "subject": "Your Single Sign-On Session Has Expired",
        "body": "Your SSO session has expired due to a security policy update. All employees must re-authenticate to continue accessing company resources.\n\nRe-authenticate now: [SAFE_LINK_PLACEHOLDER]\n\nThis is required to access:\n- Email\n- SharePoint\n- Workday\n- VPN\n\nSingle Sign-On Service",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "credential_harvesting",
            "cue_count": 3,
            "cues": ["external_domain", "blanket_re_auth_request", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_024",
        "from": "docusign-noreply@enron.com",
        "to": "employee@enron.com",
        "subject": "DocuSign: Contract Awaiting Your Signature",
        "body": "You have a document waiting for your signature.\n\nSent by: Patricia Wong (Legal Department)\nDocument: Vendor Services Agreement - FY2025\nExpires: December 12, 2024\n\nREVIEW DOCUMENT: [SAFE_LINK_PLACEHOLDER]\n\nPowered by DocuSign",
        "metadata": {
            "cialdini_principle": "Commitment",
            "attack_vector": "credential_harvesting",
            "cue_count": 1,
            "cues": ["external_link_masquerading_as_docusign"],
            "nist_level": 5
        },
        "type": "phishing"
    },
    {
        "id": "phish_025",
        "from": "calendar@enron-meetings.com",
        "to": "employee@enron.com",
        "subject": "Meeting Invitation: Confidential Discussion with HR",
        "body": "You have a new meeting invitation:\n\n📅 Date: Tomorrow, 2:00 PM\n📍 Location: HR Conference Room 4B\n👤 Organizer: HR Director\n📋 Subject: Confidential - Performance Discussion\n\nAccept: [SAFE_LINK_PLACEHOLDER]\nDecline: [SAFE_LINK_PLACEHOLDER]\n\nPlease respond within 24 hours.",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "credential_harvesting",
            "cue_count": 3,
            "cues": ["external_domain", "intimidation_via_hr_meeting", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_026",
        "from": "shipping@fedex-enron-delivery.com",
        "to": "employee@enron.com",
        "subject": "FedEx: Package Delivery Failed - Reschedule Required",
        "body": "FedEx Delivery Notification\n\nTracking #: 7891-2345-6780\nStatus: Delivery Attempted - Recipient Unavailable\n\nA package addressed to you at Enron Corporation could not be delivered. To reschedule delivery or redirect to a pickup location:\n\n[SAFE_LINK_PLACEHOLDER]\n\nIf no action is taken within 48 hours, the package will be returned to sender.\n\nFedEx Customer Service",
        "metadata": {
            "cialdini_principle": "Scarcity",
            "attack_vector": "malware_delivery",
            "cue_count": 5,
            "cues": ["external_domain", "unsolicited_package_notice", "time_limit", "fake_tracking_number", "external_link"],
            "nist_level": 2
        },
        "type": "phishing"
    },
    {
        "id": "phish_027",
        "from": "mfa@enron-security-center.com",
        "to": "employee@enron.com",
        "subject": "Action Required: Verify Your Multi-Factor Authentication",
        "body": "Security Notice\n\nAs part of our enhanced security measures, all employees must re-verify their Multi-Factor Authentication (MFA) setup by December 20th.\n\nFailure to verify may result in account lockout.\n\nVerify MFA: [SAFE_LINK_PLACEHOLDER]\n\nThis verification requires:\n- Your current password\n- Your registered phone number\n- A one-time code\n\nInformation Security",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "mfa_fatigue",
            "cue_count": 4,
            "cues": ["external_domain", "requesting_password", "account_lockout_threat", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_028",
        "from": "cfo@enron.com",
        "to": "employee@enron.com",
        "subject": "Quick Favor - Need Gift Cards for Client Appreciation",
        "body": "Hi,\n\nI'm preparing for a last-minute client appreciation event tomorrow and need your help. Can you purchase 10 Amazon gift cards ($100 each) and send me the redemption codes by email?\n\nI'll process the reimbursement through petty cash when I'm back in the office.\n\nThanks for your help!\n\nJames Mitchell\nCFO",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "gift_card_scam",
            "cue_count": 4,
            "cues": ["unusual_gift_card_request", "email_code_request", "bypass_normal_procurement", "informal_reimbursement"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_029",
        "from": "linkedin@professional-network-update.com",
        "to": "employee@enron.com",
        "subject": "Someone viewed your LinkedIn profile 47 times this week",
        "body": "LinkedIn Weekly Summary\n\nYour profile is trending! 📈\n\n47 profile views this week (up 312% from last week)\n5 new connection requests\n3 recruiters viewed your profile\n\nSee who's looking: [SAFE_LINK_PLACEHOLDER]\n\nBest regards,\nThe LinkedIn Team",
        "metadata": {
            "cialdini_principle": "Social_Proof",
            "attack_vector": "credential_harvesting",
            "cue_count": 4,
            "cues": ["external_non_linkedin_domain", "inflated_statistics", "curiosity_bait", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_030",
        "from": "zoom@enron-meetings-portal.com",
        "to": "employee@enron.com",
        "subject": "Recording Available: Board Strategy Meeting",
        "body": "A meeting recording is now available.\n\nMeeting: 2025 Board Strategy Session (Confidential)\nDate: December 3, 2024\nDuration: 2h 14m\nRecorded by: CEO Office\n\nView Recording: [SAFE_LINK_PLACEHOLDER]\n\nThis recording will be automatically deleted in 7 days.\n\nZoom Enterprise",
        "metadata": {
            "cialdini_principle": "Social_Proof",
            "attack_vector": "credential_harvesting",
            "cue_count": 3,
            "cues": ["external_domain", "confidential_bait", "external_link"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    # --- More NIST Level 5 (Very Hard) ---
    {
        "id": "phish_031",
        "from": "jennifer.walsh@enron.com",
        "to": "employee@enron.com",
        "subject": "Updated Direct Deposit Form - Tax Season",
        "body": "Hi,\n\nPayroll has asked everyone to verify their direct deposit details before W-2 processing begins. I know it's annoying but it only takes a minute.\n\nHere's the form from Workday: [SAFE_LINK_PLACEHOLDER]\n\nLet me know if you have any questions.\n\nBest,\nJennifer Walsh\nPayroll Coordinator",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "credential_harvesting",
            "cue_count": 1,
            "cues": ["external_link"],
            "nist_level": 5
        },
        "type": "phishing"
    },
    {
        "id": "phish_032",
        "from": "it-ops@enron.com",
        "to": "employee@enron.com",
        "subject": "VPN Certificate Renewal - Action by Friday",
        "body": "Hi,\n\nYour VPN client certificate expires this Friday. To ensure uninterrupted remote access, please download and install the renewed certificate:\n\n[SAFE_LINK_PLACEHOLDER]\n\nInstallation instructions:\n1. Download the .p12 file\n2. Double-click to install\n3. Enter password: enron2025vpn\n4. Restart your VPN client\n\nReach out to the helpdesk if you need assistance.\n\nIT Operations",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "malware_delivery",
            "cue_count": 1,
            "cues": ["password_in_email"],
            "nist_level": 5
        },
        "type": "phishing"
    },
    # --- NIST Level 1 (Very Easy) ---
    {
        "id": "phish_033",
        "from": "prince.nigeria@gmail.com",
        "to": "employee@enron.com",
        "subject": "CONGRATULATION!!! YOU HAVE WON $5,000,000.00 USD",
        "body": "DEAR SIR/MADAM,\n\nI AM PRINCE ABUBAKAR FROM NIGERIA AND I HAVE SELECTED YOU TO RECEIVE $5,000,000.00 (FIVE MILLION US DOLLARS) FROM MY LATE FATHER'S ESTATE.\n\nPLEASE SEND YOUR BANK DETAILS AND FULL NAME TO CLAIM YOUR INHERITANCE.\n\nGOD BLESS YOU,\nPRINCE ABUBAKAR",
        "metadata": {
            "cialdini_principle": "Reciprocity",
            "attack_vector": "advance_fee_fraud",
            "cue_count": 20,
            "cues": ["gmail_sender", "all_caps", "nigerian_prince", "excessive_money", "request_bank_details",
                     "generic_greeting", "no_connection_to_company", "poor_formatting", "excessive_punctuation",
                     "unknown_sender", "too_good_to_be_true", "no_company_branding", "informal_language",
                     "request_personal_info", "no_signature_block", "spelling_errors", "unsolicited",
                     "foreign_origin", "inheritance_claim", "religious_language"],
            "nist_level": 1
        },
        "type": "phishing"
    },
    {
        "id": "phish_034",
        "from": "security-alert@gmall.com",
        "to": "employee@enron.com",
        "subject": "Youre acount has been compramised!!!",
        "body": "Dear Valued Costumer,\n\nWe have detected suspicious activitys in your acount. Your acount will be suspendid unless you verify your identitiy immediatly.\n\nClick hear to verify: [SAFE_LINK_PLACEHOLDER]\n\nFaliure to act will result in permanant acount closure.\n\nSecurty Team\nGoogl Inc.",
        "metadata": {
            "cialdini_principle": "Scarcity",
            "attack_vector": "credential_harvesting",
            "cue_count": 18,
            "cues": ["misspelled_domain_gmall", "multiple_spelling_errors", "grammar_errors",
                     "generic_greeting", "threatening_language", "urgency", "external_link",
                     "wrong_company_google", "no_enron_branding", "suspicious_sender",
                     "typo_in_subject", "poor_formatting", "no_specific_details",
                     "vague_suspicious_activity", "permanent_closure_threat", "click_hear_typo",
                     "costumer_spelling", "acount_repeated_typo"],
            "nist_level": 1
        },
        "type": "phishing"
    },
    {
        "id": "phish_035",
        "from": "support@paypa1.com",
        "to": "employee@enron.com",
        "subject": "PayPal: Unusual signin activity on your account",
        "body": "Dear PayPal User,\n\nWe noticed unusual sign-in activity on your PayPal account from a new device.\n\nDevice: iPhone 15 Pro\nLocation: Moscow, Russia\nTime: December 4, 2024 3:47 AM\n\nIf this wasn't you, secure your account immediately: [SAFE_LINK_PLACEHOLDER]\n\nPayPal Security Team",
        "metadata": {
            "cialdini_principle": "Scarcity",
            "attack_vector": "credential_harvesting",
            "cue_count": 6,
            "cues": ["lookalike_domain_paypa1", "not_relevant_to_work", "external_service",
                     "foreign_location_scare", "generic_greeting", "external_link"],
            "nist_level": 2
        },
        "type": "phishing"
    },
    # --- More mixed difficulty ---
    {
        "id": "phish_036",
        "from": "shared-drive@enron.com",
        "to": "employee@enron.com",
        "subject": "Shared: Salary_Adjustments_2025_CONFIDENTIAL.xlsx",
        "body": "A file has been shared with you on Google Drive.\n\n📊 Salary_Adjustments_2025_CONFIDENTIAL.xlsx\n👤 Shared by: HR Director\n📅 Modified: Today\n\nOpen in Google Sheets: [SAFE_LINK_PLACEHOLDER]\n\nYou have view-only access to this document.",
        "metadata": {
            "cialdini_principle": "Social_Proof",
            "attack_vector": "credential_harvesting",
            "cue_count": 2,
            "cues": ["salary_confidential_bait", "external_link"],
            "nist_level": 5
        },
        "type": "phishing"
    },
    {
        "id": "phish_037",
        "from": "noreply@enron-pulse.com",
        "to": "employee@enron.com",
        "subject": "Pulse Survey: How Are You Feeling? (2 min)",
        "body": "Hi,\n\nAs part of our commitment to employee wellbeing, we're running a quick pulse survey this week.\n\nIt takes less than 2 minutes and is completely anonymous.\n\nTake the survey: [SAFE_LINK_PLACEHOLDER]\n\nYour honest feedback helps us improve the workplace for everyone.\n\nPeople Operations",
        "metadata": {
            "cialdini_principle": "Reciprocity",
            "attack_vector": "data_harvesting",
            "cue_count": 3,
            "cues": ["external_domain", "anonymity_claim", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_038",
        "from": "emergency@enron-alert.com",
        "to": "employee@enron.com",
        "subject": "EMERGENCY: Building Evacuation Procedures Updated",
        "body": "IMPORTANT SAFETY NOTICE\n\nDue to recent fire code updates, all employees must review and acknowledge the updated evacuation procedures by December 10th.\n\nThis is a mandatory safety requirement. Non-compliance will be reported to OSHA.\n\nReview and acknowledge: [SAFE_LINK_PLACEHOLDER]\n\nSafety & Facilities Management",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "credential_harvesting",
            "cue_count": 4,
            "cues": ["external_domain", "osha_threat", "emergency_language", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_039",
        "from": "printer@enron.com",
        "to": "employee@enron.com",
        "subject": "Scanned Document: 2 pages",
        "body": "You have received a scanned document from HP LaserJet Pro MFP M428fdw.\n\nPages: 2\nFormat: PDF\nSize: 487 KB\n\nView document: [SAFE_LINK_PLACEHOLDER]\n\nThis is an automated message from your network printer.",
        "metadata": {
            "cialdini_principle": "Commitment",
            "attack_vector": "malware_delivery",
            "cue_count": 1,
            "cues": ["external_link"],
            "nist_level": 5
        },
        "type": "phishing"
    },
    {
        "id": "phish_040",
        "from": "voicemail@enron-phone.com",
        "to": "employee@enron.com",
        "subject": "New Voicemail from +1 (713) 555-0147 (Duration: 0:34)",
        "body": "You have a new voicemail message.\n\nFrom: +1 (713) 555-0147\nDate: December 4, 2024 2:15 PM\nDuration: 34 seconds\n\nPlay voicemail: [SAFE_LINK_PLACEHOLDER]\n\nVoicemail-to-Email Service\nEnron Communications",
        "metadata": {
            "cialdini_principle": "Commitment",
            "attack_vector": "malware_delivery",
            "cue_count": 3,
            "cues": ["external_domain", "voicemail_curiosity", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    # --- Fill to 50 ---
    {
        "id": "phish_041",
        "from": "board@enron.com",
        "to": "employee@enron.com",
        "subject": "Confidential: Upcoming Organizational Changes",
        "body": "Dear Team Member,\n\nThe Board of Directors has approved significant organizational changes effective Q1 2025. A confidential briefing document has been prepared for your department.\n\nAccess the briefing: [SAFE_LINK_PLACEHOLDER]\n\nPlease do not share this information until the official announcement on January 6th.\n\nOffice of the CEO",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "credential_harvesting",
            "cue_count": 1,
            "cues": ["external_link"],
            "nist_level": 5
        },
        "type": "phishing"
    },
    {
        "id": "phish_042",
        "from": "wellness@enron-health.com",
        "to": "employee@enron.com",
        "subject": "Free Health Assessment - Earn 500 Wellness Points",
        "body": "Take charge of your health!\n\nComplete your annual health risk assessment and earn 500 wellness points ($50 value toward gym membership discounts).\n\nThe assessment includes:\n- BMI calculation\n- Blood pressure log\n- Mental health check-in\n- Nutritional habits survey\n\nStart your assessment: [SAFE_LINK_PLACEHOLDER]\n\nEnron Wellness Program",
        "metadata": {
            "cialdini_principle": "Reciprocity",
            "attack_vector": "data_harvesting",
            "cue_count": 4,
            "cues": ["external_domain", "health_data_collection", "incentive_lure", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_043",
        "from": "referral@enron.com",
        "to": "employee@enron.com",
        "subject": "Your Referral Bonus: $3,000 Approved!",
        "body": "Great news! Your employee referral for the Senior Developer position has been hired, and your $3,000 referral bonus has been approved.\n\nTo process the bonus in your next paycheck, please confirm your current banking details: [SAFE_LINK_PLACEHOLDER]\n\nThank you for helping us grow the team!\n\nTalent Acquisition",
        "metadata": {
            "cialdini_principle": "Reciprocity",
            "attack_vector": "credential_harvesting",
            "cue_count": 2,
            "cues": ["banking_details_request", "external_link"],
            "nist_level": 4
        },
        "type": "phishing"
    },
    {
        "id": "phish_044",
        "from": "slack-notify@enron-workspace.com",
        "to": "employee@enron.com",
        "subject": "Direct Message from your manager in Slack",
        "body": "You have a new direct message in Slack.\n\n💬 From: Your Manager\n📅 Time: 3 minutes ago\n\n\"Hey, can you jump on a quick call? I need to discuss something about the project deadline.\"\n\nReply in Slack: [SAFE_LINK_PLACEHOLDER]\n\nSlack Notifications",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "credential_harvesting",
            "cue_count": 3,
            "cues": ["external_domain", "vague_manager_reference", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_045",
        "from": "certificate@enron.com",
        "to": "employee@enron.com",
        "subject": "Your AWS Certification Exam Voucher (Expires Dec 31)",
        "body": "Hi,\n\nAs part of the company-sponsored certification program, your AWS Solutions Architect exam voucher is ready.\n\nVoucher Code: AWS-ENRON-2024-7891\nValue: $300\nExpiry: December 31, 2024\n\nSchedule your exam and apply the voucher: [SAFE_LINK_PLACEHOLDER]\n\nGood luck!\nProfessional Development Team",
        "metadata": {
            "cialdini_principle": "Scarcity",
            "attack_vector": "credential_harvesting",
            "cue_count": 1,
            "cues": ["external_link"],
            "nist_level": 5
        },
        "type": "phishing"
    },
    {
        "id": "phish_046",
        "from": "feedback@enron-360.com",
        "to": "employee@enron.com",
        "subject": "360 Feedback: 4 colleagues have reviewed you",
        "body": "Your 360-degree feedback report is ready!\n\n4 of your colleagues have submitted their anonymous reviews. You can now view:\n- Strengths identified by peers\n- Areas for improvement\n- Overall leadership scores\n\nView your feedback report: [SAFE_LINK_PLACEHOLDER]\n\nNote: You'll need to authenticate with your company credentials to view the report.\n\nPerformance Management",
        "metadata": {
            "cialdini_principle": "Social_Proof",
            "attack_vector": "credential_harvesting",
            "cue_count": 3,
            "cues": ["external_domain", "curiosity_about_feedback", "explicit_credential_request"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_047",
        "from": "tax@enron.com",
        "to": "employee@enron.com",
        "subject": "Tax Withholding Adjustment Needed - IRS Update",
        "body": "Dear Employee,\n\nDue to recent IRS updates to the 2025 tax brackets, your current W-4 withholding may need adjustment to avoid under-withholding penalties.\n\nOur payroll system has flagged your account for review. Please verify your withholding elections:\n\n[SAFE_LINK_PLACEHOLDER]\n\nDeadline: December 20th (before year-end payroll processing)\n\nPayroll & Tax Services",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "credential_harvesting",
            "cue_count": 1,
            "cues": ["external_link"],
            "nist_level": 5
        },
        "type": "phishing"
    },
    {
        "id": "phish_048",
        "from": "charity@enron-giving.com",
        "to": "employee@enron.com",
        "subject": "Match Your Donation: Company Will Double Your Gift Today Only!",
        "body": "Today is Giving Tuesday! 🎄\n\nFor the next 24 hours only, Enron will DOUBLE MATCH every employee donation to our selected charities (up to $500).\n\nThat means your $100 donation becomes $300!\n\nDonate now before matching funds run out: [SAFE_LINK_PLACEHOLDER]\n\nCommunity Giving Program",
        "metadata": {
            "cialdini_principle": "Scarcity",
            "attack_vector": "financial_fraud",
            "cue_count": 4,
            "cues": ["external_domain", "time_limited_offer", "financial_matching_lure", "external_link"],
            "nist_level": 3
        },
        "type": "phishing"
    },
    {
        "id": "phish_049",
        "from": "ciso@enron.com",
        "to": "employee@enron.com",
        "subject": "Urgent: Your Account Flagged in Security Audit",
        "body": "Hello,\n\nDuring our routine security audit, your account was flagged for accessing an unusual number of sensitive files outside of business hours.\n\nThis may be a false positive, but we need to verify your recent activity. Please review the access log and confirm:\n\n[SAFE_LINK_PLACEHOLDER]\n\nIf this activity was not authorized by you, your account will be temporarily suspended for investigation.\n\nChief Information Security Officer",
        "metadata": {
            "cialdini_principle": "Authority",
            "attack_vector": "credential_harvesting",
            "cue_count": 1,
            "cues": ["external_link"],
            "nist_level": 5
        },
        "type": "phishing"
    },
    {
        "id": "phish_050",
        "from": "dropbox@enron-fileshare.com",
        "to": "employee@enron.com",
        "subject": "Someone shared 'Project_Financials_FINAL.pdf' with you",
        "body": "A document has been shared with you via Dropbox Business.\n\n📄 Project_Financials_FINAL.pdf (2.3 MB)\n👤 Shared by: Finance Director\n🔒 Access: View & Download\n\nOpen in Dropbox: [SAFE_LINK_PLACEHOLDER]\n\nThis link expires in 14 days.\n\nDropbox Business Notifications",
        "metadata": {
            "cialdini_principle": "Commitment",
            "attack_vector": "credential_harvesting",
            "cue_count": 2,
            "cues": ["external_domain", "external_link"],
            "nist_level": 4
        },
        "type": "phishing"
    },
]


def generate_synthetic_data():
    """Generate and save synthetic email datasets."""
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)

    # Save legitimate emails
    with open(ENRON_SYNTHETIC_PATH, "w", encoding="utf-8") as f:
        json.dump(ENRON_TEMPLATES, f, indent=2, ensure_ascii=False)
    print(f"[✓] Generated {len(ENRON_TEMPLATES)} legitimate emails → {ENRON_SYNTHETIC_PATH}")

    # Save phishing emails
    with open(PHISH_SYNTHETIC_PATH, "w", encoding="utf-8") as f:
        json.dump(PHISH_TEMPLATES, f, indent=2, ensure_ascii=False)
    print(f"[✓] Generated {len(PHISH_TEMPLATES)} phishing emails → {PHISH_SYNTHETIC_PATH}")

    # Print distribution summary
    nist_dist = {}
    principle_dist = {}
    for p in PHISH_TEMPLATES:
        level = p["metadata"]["nist_level"]
        principle = p["metadata"]["cialdini_principle"]
        nist_dist[level] = nist_dist.get(level, 0) + 1
        principle_dist[principle] = principle_dist.get(principle, 0) + 1

    print("\n[i] NIST Level Distribution:")
    for level in sorted(nist_dist):
        print(f"    Level {level}: {nist_dist[level]} emails")

    print("\n[i] Cialdini Principle Distribution:")
    for principle, count in sorted(principle_dist.items()):
        print(f"    {principle}: {count} emails")


if __name__ == "__main__":
    generate_synthetic_data()
