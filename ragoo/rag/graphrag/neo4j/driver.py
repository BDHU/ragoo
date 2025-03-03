from dataclasses import dataclass

from neo4j import GraphDatabase

@dataclass
class Neo4jDriverConfig():
    url: str
    auth: tuple

def init_neo4j_driver(neo4j_driver_config: Neo4jDriverConfig):
    driver = GraphDatabase.driver(neo4j_driver_config.url, auth=neo4j_driver_config.auth)
    return driver