import json
import os
import re
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache


@dataclass
class Entity:
    """数据库实体"""
    id: str
    domain: str
    name: str
    attributes: Dict[str, Any] = field(default_factory=dict)

    def matches(self, constraints: Dict[str, Any], fuzzy: bool = True) -> bool:
        """
        检查实体是否匹配约束条件

        Args:
            constraints: 约束条件字典
            fuzzy: 是否使用模糊匹配

        Returns:
            是否匹配
        """
        for key, value in constraints.items():
            if value is None or value == '' or value == 'dontcare':
                continue

            entity_value = self.attributes.get(key, self.attributes.get(key.lower()))

            if entity_value is None:
                # 尝试别名
                entity_value = self._get_aliased_value(key)

            if entity_value is None:
                return False

            if not self._value_matches(entity_value, value, fuzzy):
                return False

        return True

    def _get_aliased_value(self, key: str) -> Optional[Any]:
        """获取别名属性值"""
        aliases = {
            'pricerange': ['price', 'price_range'],
            'area': ['location', 'area_name'],
            'food': ['cuisine', 'food_type'],
            'type': ['hotel_type', 'attraction_type'],
            'stars': ['star', 'rating'],
            'departure': ['depart', 'from'],
            'destination': ['dest', 'to'],
            'leaveat': ['leave_at', 'depart_time'],
            'arriveby': ['arrive_by', 'arrival_time'],
        }

        for alias in aliases.get(key.lower(), []):
            if alias in self.attributes:
                return self.attributes[alias]

        return None

    def _value_matches(self, entity_val: Any, query_val: Any, fuzzy: bool) -> bool:
        """检查值是否匹配"""
        entity_str = str(entity_val).lower().strip()
        query_str = str(query_val).lower().strip()

        if entity_str == query_str:
            return True

        if fuzzy:
            # 部分匹配
            if query_str in entity_str or entity_str in query_str:
                return True

            # 价格范围规范化
            price_mappings = {
                'cheap': ['cheap', 'low', 'budget'],
                'moderate': ['moderate', 'medium', 'mid'],
                'expensive': ['expensive', 'high', 'pricey']
            }
            for canonical, variants in price_mappings.items():
                if query_str in variants and entity_str in variants:
                    return True

        return False


class MultiWOZDatabase:
    """
    MultiWOZ 数据库

    支持五个领域：
    - restaurant: 餐厅
    - hotel: 酒店
    - attraction: 景点
    - train: 火车
    - taxi: 出租车
    """

    DOMAINS = ['restaurant', 'hotel', 'attraction', 'train', 'taxi']

    def __init__(self, db_path: str = None):
        """
        初始化数据库

        Args:
            db_path: 数据库文件路径（JSON 格式）
        """
        self.db_path = db_path
        self.entities: Dict[str, List[Entity]] = defaultdict(list)
        self._loaded = False

        if db_path and os.path.exists(db_path):
            self.load(db_path)
        else:
            # 初始化示例数据
            self._init_sample_data()

    def load(self, db_path: str):
        """加载数据库"""
        with open(db_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        for domain in self.DOMAINS:
            if domain in data:
                for item in data[domain]:
                    entity = Entity(
                        id=item.get('id', f"{domain}_{len(self.entities[domain])}"),
                        domain=domain,
                        name=item.get('name', ''),
                        attributes=item
                    )
                    self.entities[domain].append(entity)

        self._loaded = True
        print(f"Loaded database from {db_path}")
        for domain, entities in self.entities.items():
            print(f"  {domain}: {len(entities)} entities")

    def _init_sample_data(self):
        """初始化示例数据（用于测试）"""
        # 餐厅数据
        sample_restaurants = [
            {
                'id': 'rest_1',
                'name': 'pizza hut city centre',
                'food': 'italian',
                'pricerange': 'moderate',
                'area': 'centre',
                'address': '123 Main Street',
                'phone': '01onal phone number',
                'postcode': 'cb21ab'
            },
            {
                'id': 'rest_2',
                'name': 'the golden curry',
                'food': 'indian',
                'pricerange': 'cheap',
                'area': 'south',
                'address': '45 South Road',
                'phone': '01223456789',
                'postcode': 'cb23cd'
            },
            {
                'id': 'rest_3',
                'name': 'cambridge chop house',
                'food': 'british',
                'pricerange': 'expensive',
                'area': 'centre',
                'address': '1 Kings Parade',
                'phone': '01223359506',
                'postcode': 'cb21sj'
            }
        ]

        # 酒店数据
        sample_hotels = [
            {
                'id': 'hotel_1',
                'name': 'the cambridge belfry',
                'type': 'hotel',
                'pricerange': 'expensive',
                'area': 'west',
                'stars': 4,
                'internet': 'yes',
                'parking': 'yes',
                'phone': '01onal phone number',
                'postcode': 'cb23pe'
            },
            {
                'id': 'hotel_2',
                'name': 'alexander bed and breakfast',
                'type': 'guesthouse',
                'pricerange': 'cheap',
                'area': 'centre',
                'stars': 3,
                'internet': 'yes',
                'parking': 'no',
                'phone': '01223525725',
                'postcode': 'cb21dp'
            }
        ]

        # 景点数据
        sample_attractions = [
            {
                'id': 'attr_1',
                'name': 'cambridge university botanic gardens',
                'type': 'park',
                'area': 'centre',
                'entrance_fee': 'free',
                'address': 'Bateman Street',
                'phone': '01223336265',
                'postcode': 'cb21jf'
            },
            {
                'id': 'attr_2',
                'name': 'fitzwilliam museum',
                'type': 'museum',
                'area': 'centre',
                'entrance_fee': 'free',
                'address': 'Trumpington Street',
                'phone': '01223332900',
                'postcode': 'cb21rb'
            }
        ]

        # 火车数据
        sample_trains = [
            {
                'id': 'train_1',
                'trainid': 'TR0001',
                'departure': 'cambridge',
                'destination': 'london kings cross',
                'day': 'monday',
                'leaveat': '09:00',
                'arriveby': '10:05',
                'duration': '65 minutes',
                'price': '23.60'
            },
            {
                'id': 'train_2',
                'trainid': 'TR0002',
                'departure': 'cambridge',
                'destination': 'london kings cross',
                'day': 'monday',
                'leaveat': '10:00',
                'arriveby': '11:05',
                'duration': '65 minutes',
                'price': '23.60'
            }
        ]

        # 添加到数据库
        for item in sample_restaurants:
            self.entities['restaurant'].append(Entity(
                id=item['id'], domain='restaurant',
                name=item['name'], attributes=item
            ))

        for item in sample_hotels:
            self.entities['hotel'].append(Entity(
                id=item['id'], domain='hotel',
                name=item['name'], attributes=item
            ))

        for item in sample_attractions:
            self.entities['attraction'].append(Entity(
                id=item['id'], domain='attraction',
                name=item['name'], attributes=item
            ))

        for item in sample_trains:
            self.entities['train'].append(Entity(
                id=item['id'], domain='train',
                name=item.get('trainid', ''), attributes=item
            ))

    def query(
        self,
        domain: str,
        constraints: Dict[str, Any] = None,
        fuzzy: bool = True,
        limit: int = None
    ) -> List[Entity]:
        """
        查询数据库

        Args:
            domain: 领域名称
            constraints: 约束条件
            fuzzy: 是否模糊匹配
            limit: 返回结果数量限制

        Returns:
            匹配的实体列表
        """
        if domain not in self.entities:
            return []

        constraints = constraints or {}

        results = []
        for entity in self.entities[domain]:
            if entity.matches(constraints, fuzzy):
                results.append(entity)

        if limit:
            results = results[:limit]

        return results

    def get_by_name(self, domain: str, name: str) -> Optional[Entity]:
        """按名称获取实体"""
        name_lower = name.lower().strip()

        for entity in self.entities.get(domain, []):
            if entity.name.lower().strip() == name_lower:
                return entity

        # 模糊匹配
        for entity in self.entities.get(domain, []):
            if name_lower in entity.name.lower() or entity.name.lower() in name_lower:
                return entity

        return None

    def get_available_slots(self, domain: str) -> List[str]:
        """获取领域可用的槽位"""
        domain_slots = {
            'restaurant': ['name', 'food', 'pricerange', 'area', 'address', 'phone', 'postcode'],
            'hotel': ['name', 'type', 'pricerange', 'area', 'stars', 'internet', 'parking', 'phone', 'postcode'],
            'attraction': ['name', 'type', 'area', 'entrance_fee', 'address', 'phone', 'postcode'],
            'train': ['trainid', 'departure', 'destination', 'day', 'leaveat', 'arriveby', 'duration', 'price'],
            'taxi': ['departure', 'destination', 'leaveat', 'arriveby', 'car_type', 'phone']
        }
        return domain_slots.get(domain, [])

    def count(self, domain: str) -> int:
        """统计领域实体数量"""
        return len(self.entities.get(domain, []))


class BookingSystem:
    """
    预订系统

    处理餐厅、酒店、火车等的预订请求
    """

    def __init__(self, database: MultiWOZDatabase):
        self.database = database
        self.bookings: Dict[str, Dict] = {}
        self._booking_counter = 0

    def book_restaurant(
        self,
        name: str,
        day: str,
        time: str,
        people: int
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        预订餐厅

        Returns:
            (成功与否, 预订详情或错误信息)
        """
        # 查找餐厅
        restaurant = self.database.get_by_name('restaurant', name)

        if not restaurant:
            return False, {
                'error': 'ERROR_NOT_FOUND',
                'message': f"Restaurant '{name}' not found"
            }

        # 验证参数
        if not day or not time or not people:
            return False, {
                'error': 'ERROR_INVALID_PARAMS',
                'message': 'Missing required booking parameters'
            }

        if people < 1 or people > 8:
            return False, {
                'error': 'ERROR_INVALID_PARAMS',
                'message': 'Number of people must be between 1 and 8'
            }

        # 模拟预订成功
        self._booking_counter += 1
        reference = f"RES{self._booking_counter:05d}"

        booking = {
            'reference': reference,
            'domain': 'restaurant',
            'name': restaurant.name,
            'day': day,
            'time': time,
            'people': people,
            'phone': restaurant.attributes.get('phone', ''),
            'address': restaurant.attributes.get('address', '')
        }

        self.bookings[reference] = booking

        return True, booking

    def book_hotel(
        self,
        name: str,
        day: str,
        stay: int,
        people: int
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        预订酒店

        Returns:
            (成功与否, 预订详情或错误信息)
        """
        hotel = self.database.get_by_name('hotel', name)

        if not hotel:
            return False, {
                'error': 'ERROR_NOT_FOUND',
                'message': f"Hotel '{name}' not found"
            }

        if not day or not stay or not people:
            return False, {
                'error': 'ERROR_INVALID_PARAMS',
                'message': 'Missing required booking parameters'
            }

        if stay < 1 or stay > 7:
            return False, {
                'error': 'ERROR_INVALID_PARAMS',
                'message': 'Stay must be between 1 and 7 nights'
            }

        self._booking_counter += 1
        reference = f"HOT{self._booking_counter:05d}"

        booking = {
            'reference': reference,
            'domain': 'hotel',
            'name': hotel.name,
            'day': day,
            'stay': stay,
            'people': people,
            'phone': hotel.attributes.get('phone', ''),
            'address': hotel.attributes.get('address', '')
        }

        self.bookings[reference] = booking

        return True, booking

    def book_train(
        self,
        trainid: str = None,
        departure: str = None,
        destination: str = None,
        day: str = None,
        leaveat: str = None,
        people: int = 1
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        预订火车票

        Returns:
            (成功与否, 预订详情或错误信息)
        """
        # 查找火车
        constraints = {}
        if trainid:
            constraints['trainid'] = trainid
        if departure:
            constraints['departure'] = departure
        if destination:
            constraints['destination'] = destination
        if day:
            constraints['day'] = day
        if leaveat:
            constraints['leaveat'] = leaveat

        trains = self.database.query('train', constraints)

        if not trains:
            return False, {
                'error': 'ERROR_NOT_FOUND',
                'message': 'No matching train found'
            }

        train = trains[0]

        self._booking_counter += 1
        reference = f"TRN{self._booking_counter:05d}"

        price_str = train.attributes.get('price', '0')
        try:
            unit_price = float(price_str.replace('pounds', '').strip())
        except:
            unit_price = 0

        booking = {
            'reference': reference,
            'domain': 'train',
            'trainid': train.attributes.get('trainid', ''),
            'departure': train.attributes.get('departure', ''),
            'destination': train.attributes.get('destination', ''),
            'day': train.attributes.get('day', ''),
            'leaveat': train.attributes.get('leaveat', ''),
            'arriveby': train.attributes.get('arriveby', ''),
            'people': people,
            'total_price': unit_price * people
        }

        self.bookings[reference] = booking

        return True, booking

    def book_taxi(
        self,
        departure: str,
        destination: str,
        leaveat: str = None,
        arriveby: str = None
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        预订出租车

        Returns:
            (成功与否, 预订详情或错误信息)
        """
        if not departure or not destination:
            return False, {
                'error': 'ERROR_INVALID_PARAMS',
                'message': 'Departure and destination are required'
            }

        if not leaveat and not arriveby:
            return False, {
                'error': 'ERROR_INVALID_PARAMS',
                'message': 'Either leave time or arrive time is required'
            }

        self._booking_counter += 1
        reference = f"TAX{self._booking_counter:05d}"

        # 模拟出租车信息
        car_types = ['blue toyota', 'red honda', 'white bmw', 'black mercedes']
        import random
        car = random.choice(car_types)
        phone = f"07{random.randint(100000000, 999999999)}"

        booking = {
            'reference': reference,
            'domain': 'taxi',
            'departure': departure,
            'destination': destination,
            'leaveat': leaveat,
            'arriveby': arriveby,
            'car_type': car,
            'phone': phone
        }

        self.bookings[reference] = booking

        return True, booking

    def get_booking(self, reference: str) -> Optional[Dict[str, Any]]:
        """获取预订信息"""
        return self.bookings.get(reference)


# 单例数据库实例
_database_instance: Optional[MultiWOZDatabase] = None
_booking_instance: Optional[BookingSystem] = None


def get_database(db_path: str = None) -> MultiWOZDatabase:
    """获取数据库单例"""
    global _database_instance
    if _database_instance is None:
        _database_instance = MultiWOZDatabase(db_path)
    return _database_instance


def get_booking_system(db_path: str = None) -> BookingSystem:
    """获取预订系统单例"""
    global _booking_instance
    if _booking_instance is None:
        database = get_database(db_path)
        _booking_instance = BookingSystem(database)
    return _booking_instance
