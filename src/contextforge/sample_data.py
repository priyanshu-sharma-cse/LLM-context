"""Sample college-helpdesk documents used by the demo and the evals."""
from .retriever import Document

SAMPLE_DOCUMENTS = [
    Document(
        id="library",
        title="Central library timings",
        text=(
            "The central library is open from 8 AM to 10 PM on weekdays. "
            "On Sundays the library opens from 10 AM to 5 PM. "
            "Students can borrow up to four books at a time for 14 days."
        ),
    ),
    Document(
        id="refund",
        title="Fee refund policy",
        text=(
            "Students can request a full fee refund within 15 days of payment. "
            "After 15 days, only 50 percent of the tuition fee is refunded. "
            "Refund requests must be submitted at the accounts office."
        ),
    ),
    Document(
        id="hostel",
        title="Hostel rules",
        text=(
            "The hostel gate closes at 9:30 PM every night. "
            "Late entry after 9:30 PM needs written permission from the warden. "
            "Visitors are allowed in the hostel common room until 7 PM."
        ),
    ),
    Document(
        id="exams",
        title="Examination schedule",
        text=(
            "End-semester examinations begin on 12 May. "
            "Admit cards are issued one week before the examinations begin. "
            "Students must carry their admit card and college ID to every exam."
        ),
    ),
    Document(
        id="placement",
        title="Placement cell",
        text=(
            "The placement cell conducts mock interviews every Friday. "
            "Students must register on the placement portal before applying to companies. "
            "Resume reviews are available at the placement cell office."
        ),
    ),
]
