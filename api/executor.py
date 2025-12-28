import json
import re
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum

from api.database import (
    MultiWOZDatabase,
    BookingSystem,
    get_database,
    get_booking_system
)


class FeedbackType(Enum):
    """反馈类型"""
    SUCCESS = "SUCCESS"
    ERROR_API = "ERROR_API"
    ERROR_EMPTY_RESULT = "ERROR_EMPTY_RESULT"
    ERROR_INVALID_PARAMS = "ERROR_INVALID_PARAMS"
    ERROR_TIMEOUT = "ERROR_TIMEOUT"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    NO_FEEDBACK = "NO_FEEDBACK"
    BOOKING_SUCCESS = "BOOKING_SUCCESS"
    BOOKING_FAILED = "BOOKING_FAILED"
    QUERY_SUCCESS = "QUERY_SUCCESS"
    MULTIPLE_RESULTS = "MULTIPLE_RESULTS"


@dataclass
class APIResult:
    """API 执行结果"""
    success: bool
    feedback_type: str
    data: Dict[str, Any] = field(default_factory=dict)
    message: str = ""
    num_results: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'success': self.success,
            'feedback_type': self.feedback_type,
            'data': self.data,
            'message': self.message,
            'num_results': self.num_results
        }

    def to_feedback_string(self) -> str:
        """转换为可读的反馈字符串"""
        if self.success:
            if self.num_results > 1:
                return f"Found {self.num_results} results. {self.message}"
            elif self.num_results == 1:
                return f"Found 1 result. {self.message}"
            else:
                return self.message
        else:
            return f"Error: {self.message}"


class APIExecutor:
    """
    API 执行器

    执行模型生成的 API 调用并返回结构化的反馈

    支持的 API：
    - query_restaurants: 查询餐厅
    - query_hotels: 查询酒店
    - query_attractions: 查询景点
    - query_trains: 查询火车
    - book_restaurant: 预订餐厅
    - book_hotel: 预订酒店
    - book_train: 预订火车
    - book_taxi: 预订出租车
    """

    QUERY_APIS = ['query_restaurants', 'query_hotels', 'query_attractions', 'query_trains']
    BOOKING_APIS = ['book_restaurant', 'book_hotel', 'book_train', 'book_taxi']

    def __init__(
        self,
        database: MultiWOZDatabase = None,
        booking_system: BookingSystem = None
    ):
        """
        初始化执行器

        Args:
            database: 数据库实例
            booking_system: 预订系统实例
        """
        self.database = database or get_database()
        self.booking_system = booking_system or get_booking_system()

        # API 路由
        self._api_handlers = {
            'query_restaurants': self._query_restaurants,
            'query_hotels': self._query_hotels,
            'query_attractions': self._query_attractions,
            'query_trains': self._query_trains,
            'book_restaurant': self._book_restaurant,
            'book_hotel': self._book_hotel,
            'book_train': self._book_train,
            'book_taxi': self._book_taxi,
        }

    def execute(
        self,
        api_name: str,
        parameters: Dict[str, Any] = None
    ) -> APIResult:
        """
        执行 API 调用

        Args:
            api_name: API 名称
            parameters: API 参数

        Returns:
            APIResult
        """
        parameters = parameters or {}

        # 规范化 API 名称
        api_name = api_name.lower().strip()

        # 检查 API 是否存在
        handler = self._api_handlers.get(api_name)
        if handler is None:
            return APIResult(
                success=False,
                feedback_type=FeedbackType.ERROR_API.value,
                message=f"Unknown API: {api_name}"
            )

        try:
            # 执行 API
            result = handler(parameters)
            return result

        except Exception as e:
            return APIResult(
                success=False,
                feedback_type=FeedbackType.ERROR_API.value,
                message=f"API execution error: {str(e)}"
            )

    def execute_from_action(self, action: Dict[str, Any]) -> APIResult:
        """
        从动作字典执行 API

        Args:
            action: 包含 api_name 和 parameters 的字典

        Returns:
            APIResult
        """
        if action.get('action_type') != 'API_CALL':
            return APIResult(
                success=False,
                feedback_type=FeedbackType.NO_FEEDBACK.value,
                message="Not an API call action"
            )

        api_name = action.get('api_name', '')
        parameters = action.get('parameters', {})

        return self.execute(api_name, parameters)

    # ==================== 查询 API ====================

    def _query_restaurants(self, params: Dict[str, Any]) -> APIResult:
        """查询餐厅"""
        constraints = self._extract_query_constraints(params, [
            'food', 'pricerange', 'area', 'name'
        ])

        results = self.database.query('restaurant', constraints)

        return self._build_query_result(results, 'restaurant')

    def _query_hotels(self, params: Dict[str, Any]) -> APIResult:
        """查询酒店"""
        constraints = self._extract_query_constraints(params, [
            'type', 'pricerange', 'area', 'stars', 'internet', 'parking', 'name'
        ])

        results = self.database.query('hotel', constraints)

        return self._build_query_result(results, 'hotel')

    def _query_attractions(self, params: Dict[str, Any]) -> APIResult:
        """查询景点"""
        constraints = self._extract_query_constraints(params, [
            'type', 'area', 'name'
        ])

        results = self.database.query('attraction', constraints)

        return self._build_query_result(results, 'attraction')

    def _query_trains(self, params: Dict[str, Any]) -> APIResult:
        """查询火车"""
        constraints = self._extract_query_constraints(params, [
            'departure', 'destination', 'day', 'leaveat', 'arriveby'
        ])

        results = self.database.query('train', constraints)

        return self._build_query_result(results, 'train')

    def _extract_query_constraints(
        self,
        params: Dict[str, Any],
        allowed_keys: List[str]
    ) -> Dict[str, Any]:
        """提取查询约束"""
        constraints = {}
        for key in allowed_keys:
            if key in params and params[key]:
                constraints[key] = params[key]
        return constraints

    def _build_query_result(
        self,
        entities: List,
        domain: str
    ) -> APIResult:
        """构建查询结果"""
        num_results = len(entities)

        if num_results == 0:
            return APIResult(
                success=False,
                feedback_type=FeedbackType.ERROR_EMPTY_RESULT.value,
                message=f"No {domain}s found matching your criteria",
                num_results=0
            )

        # 提取结果数据
        data = {
            'domain': domain,
            'results': [
                {
                    'name': e.name,
                    **{k: v for k, v in e.attributes.items() if k != 'id'}
                }
                for e in entities[:5]  # 最多返回5个
            ]
        }

        if num_results == 1:
            feedback_type = FeedbackType.QUERY_SUCCESS.value
            message = f"Found 1 {domain}: {entities[0].name}"
        elif num_results <= 3:
            feedback_type = FeedbackType.QUERY_SUCCESS.value
            names = ', '.join([e.name for e in entities])
            message = f"Found {num_results} {domain}s: {names}"
        else:
            feedback_type = FeedbackType.MULTIPLE_RESULTS.value
            message = f"Found {num_results} {domain}s matching your criteria"

        return APIResult(
            success=True,
            feedback_type=feedback_type,
            data=data,
            message=message,
            num_results=num_results
        )

    # ==================== 预订 API ====================

    def _book_restaurant(self, params: Dict[str, Any]) -> APIResult:
        """预订餐厅"""
        # 提取参数
        name = params.get('name', params.get('restaurant_name', ''))
        day = params.get('day', params.get('date', ''))
        time = params.get('time', params.get('booking_time', ''))
        people = params.get('people', params.get('party_size', 1))

        # 验证必需参数
        if not name:
            return APIResult(
                success=False,
                feedback_type=FeedbackType.ERROR_INVALID_PARAMS.value,
                message="Restaurant name is required for booking"
            )

        try:
            people = int(people)
        except (TypeError, ValueError):
            people = 1

        # 执行预订
        success, result = self.booking_system.book_restaurant(name, day, time, people)

        if success:
            return APIResult(
                success=True,
                feedback_type=FeedbackType.BOOKING_SUCCESS.value,
                data=result,
                message=f"Booking confirmed. Reference: {result['reference']}"
            )
        else:
            return APIResult(
                success=False,
                feedback_type=FeedbackType.BOOKING_FAILED.value,
                message=result.get('message', 'Booking failed')
            )

    def _book_hotel(self, params: Dict[str, Any]) -> APIResult:
        """预订酒店"""
        name = params.get('name', params.get('hotel_name', ''))
        day = params.get('day', params.get('date', ''))
        stay = params.get('stay', params.get('nights', 1))
        people = params.get('people', params.get('guests', 1))

        if not name:
            return APIResult(
                success=False,
                feedback_type=FeedbackType.ERROR_INVALID_PARAMS.value,
                message="Hotel name is required for booking"
            )

        try:
            stay = int(stay)
            people = int(people)
        except (TypeError, ValueError):
            stay = 1
            people = 1

        success, result = self.booking_system.book_hotel(name, day, stay, people)

        if success:
            return APIResult(
                success=True,
                feedback_type=FeedbackType.BOOKING_SUCCESS.value,
                data=result,
                message=f"Hotel booking confirmed. Reference: {result['reference']}"
            )
        else:
            return APIResult(
                success=False,
                feedback_type=FeedbackType.BOOKING_FAILED.value,
                message=result.get('message', 'Booking failed')
            )

    def _book_train(self, params: Dict[str, Any]) -> APIResult:
        """预订火车票"""
        trainid = params.get('trainid', params.get('train_id', ''))
        departure = params.get('departure', params.get('from', ''))
        destination = params.get('destination', params.get('to', ''))
        day = params.get('day', params.get('date', ''))
        leaveat = params.get('leaveat', params.get('leave_at', ''))
        people = params.get('people', params.get('tickets', 1))

        try:
            people = int(people)
        except (TypeError, ValueError):
            people = 1

        success, result = self.booking_system.book_train(
            trainid, departure, destination, day, leaveat, people
        )

        if success:
            return APIResult(
                success=True,
                feedback_type=FeedbackType.BOOKING_SUCCESS.value,
                data=result,
                message=f"Train tickets booked. Reference: {result['reference']}"
            )
        else:
            return APIResult(
                success=False,
                feedback_type=FeedbackType.BOOKING_FAILED.value,
                message=result.get('message', 'Booking failed')
            )

    def _book_taxi(self, params: Dict[str, Any]) -> APIResult:
        """预订出租车"""
        departure = params.get('departure', params.get('from', ''))
        destination = params.get('destination', params.get('to', ''))
        leaveat = params.get('leaveat', params.get('leave_at', ''))
        arriveby = params.get('arriveby', params.get('arrive_by', ''))

        success, result = self.booking_system.book_taxi(
            departure, destination, leaveat, arriveby
        )

        if success:
            return APIResult(
                success=True,
                feedback_type=FeedbackType.BOOKING_SUCCESS.value,
                data=result,
                message=f"Taxi booked. {result['car_type']} will pick you up. Phone: {result['phone']}"
            )
        else:
            return APIResult(
                success=False,
                feedback_type=FeedbackType.BOOKING_FAILED.value,
                message=result.get('message', 'Taxi booking failed')
            )

    def get_supported_apis(self) -> List[str]:
        """获取支持的 API 列表"""
        return list(self._api_handlers.keys())


def create_api_executor(db_path: str = None) -> APIExecutor:
    """
    创建 API 执行器

    Args:
        db_path: 数据库路径

    Returns:
        APIExecutor 实例
    """
    database = get_database(db_path)
    booking_system = get_booking_system(db_path)
    return APIExecutor(database, booking_system)
