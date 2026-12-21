import uuid

from salemdex_retrieval import Dense, Many, One, Schema

# The `vn_regulation` level an article is. outline_numbers holds "<level>:<number>", and
# a chunk inside an article has "<level>:<number>" of that article as its reading_unit
ARTICLE_LEVEL = "dieu"


class Guarded(Schema):
    access_group_ids = Many(uuid.UUID, indexed=True)
    collection_id = One(uuid.UUID, indexed=True)
    document_id = One(uuid.UUID, indexed=True)
    document_version = One(int)


class KbChunks(Guarded):
    # id: uuid5(document_id, f"{version}:{position}")
    position = One(int)
    headings = Many(str)
    outline_numbers = Many(str, indexed=True)
    # The unit a reader gets whole: the article it's in ("dieu:9"), or else the chunk
    # alone ("chunk:<position>"); a window partitions by it to read an article in order
    reading_unit = One(str)
    dense = Dense(size=1024, distance="cosine")
