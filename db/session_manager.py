from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from core.config import DATABASE_URL
from db.models import Base, SessionModel, MessageModel


class SessionManager:
    def __init__(self, database_url: str = DATABASE_URL):
        self.engine = create_engine(database_url, pool_pre_ping=True)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

    def init_db(self):
        """Creates the tables in PostgreSQL if they do not exist."""
        Base.metadata.create_all(bind=self.engine)

    def create_session(self, location: str = "Скопје") -> str:
        """Creates a new session and returns the session_id UUID string."""
        db = self.SessionLocal()
        try:
            session_obj = SessionModel(location=location)
            db.add(session_obj)
            db.commit()
            db.refresh(session_obj)
            return session_obj.session_id
        finally:
            db.close()

    def add_message(self, session_id: str, role: str, content: str):
        """Stores a message (role: 'user' or 'assistant') in PostgreSQL."""
        db = self.SessionLocal()
        try:
            session_obj = db.query(SessionModel).filter(SessionModel.session_id == session_id).first()
            if session_obj:
                session_obj.last_active = datetime.utcnow()
                db.add(session_obj)

            message_obj = MessageModel(session_id=session_id, role=role, content=content)
            db.add(message_obj)
            db.commit()

        except Exception as e:
            db.rollback()
            raise e

        finally:
            db.close()

    def get_history(self, session_id: str, limit: int = 5) -> list:
        """Retrieves the last (limit) messages for a session, ordered chronologically."""
        db = self.SessionLocal()
        try:
            messages = (
                db.query(MessageModel)
                .filter(MessageModel.session_id == session_id)
                .order_by(MessageModel.created_at.desc())
                .limit(limit)
                .all()
            )
            
            messages.reverse()
            return [{"role": msg.role, "content": msg.content} for msg in messages]
        finally:
            db.close()